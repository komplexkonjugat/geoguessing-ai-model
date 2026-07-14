from pathlib import Path

import torch

from geoai.spherical import project_tangent, sample_uniform_sphere, sphere_logmap
from geoai.spherical_flow import (
    SphericalFlowConfig,
    SphericalFlowModel,
    guided_velocity,
    integrate_spherical_flow,
    load_spherical_flow_checkpoint,
    sample_flow_matching_inputs,
    sample_spherical_flow,
    spherical_flow_checkpoint_payload,
)


def small_model() -> SphericalFlowModel:
    return SphericalFlowModel(
        SphericalFlowConfig(hidden_dim=16, blocks=1, time_embedding_dim=8), pretrained=False
    )


def test_model_emits_tangent_vectors_with_expected_shape():
    model = small_model().eval()
    images = torch.randn(2, 3, 64, 64)
    points = sample_uniform_sphere((2,), "cpu", torch.float32)
    with torch.no_grad():
        features = model.encode_images(images)
        velocity = model.velocity(points, torch.tensor([0.2, 0.8]), features)
    assert velocity.shape == (2, 3)
    assert torch.allclose((points * velocity).sum(dim=-1), torch.zeros(2), atol=1e-6)


def test_flow_matching_target_and_prediction_are_tangent_and_backward_is_finite():
    model = small_model()
    targets = sample_uniform_sphere((3,), "cpu", torch.float32)
    point, path_time, target_velocity = sample_flow_matching_inputs(
        targets, generator=torch.Generator().manual_seed(11)
    )
    features = torch.randn(3, 512)
    predicted_velocity = model.velocity(point, path_time, features)
    loss = ((predicted_velocity - target_velocity) ** 2).sum(dim=-1).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.allclose((point * target_velocity).sum(dim=-1), torch.zeros(3), atol=1e-6)
    assert torch.allclose((point * predicted_velocity).sum(dim=-1), torch.zeros(3), atol=1e-6)
    assert torch.isfinite(model.final.weight.grad).all()


def test_one_step_exact_logmap_field_reaches_target():
    initial = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    target = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])

    def exact_field(point, _path_time):
        return sphere_logmap(point, target)

    result = integrate_spherical_flow(exact_field, initial, steps=1)
    assert torch.allclose(result, target, atol=2e-6)


def test_classifier_free_guidance_convention():
    class FeatureField:
        def velocity(self, point, _path_time, features):
            return project_tangent(point, features[:, :3])

    field = FeatureField()
    point = torch.tensor([[1.0, 0.0, 0.0]])
    path_time = torch.tensor([0.5])
    features = torch.tensor([[2.0, 3.0, 4.0]])
    unconditional = guided_velocity(field, point, path_time, features, 0.0)
    conditional = guided_velocity(field, point, path_time, features, 1.0)
    assert torch.equal(unconditional, torch.zeros_like(unconditional))
    assert torch.equal(conditional, project_tangent(point, features[:, :3]))


def test_vectorized_sampler_is_reproducible_finite_and_on_sphere():
    model = small_model().eval()
    features = torch.randn(2, 512)
    first = sample_spherical_flow(
        model,
        features,
        samples=4,
        steps=2,
        generator=torch.Generator().manual_seed(19),
    )
    second = sample_spherical_flow(
        model,
        features,
        samples=4,
        steps=2,
        generator=torch.Generator().manual_seed(19),
    )
    assert first.shape == (2, 4, 3)
    assert torch.equal(first, second)
    assert torch.isfinite(first).all()
    assert torch.allclose(first.norm(dim=-1), torch.ones(2, 4), atol=1e-6)


def test_checkpoint_round_trip_constructs_encoder_without_pretrained_weights(
    tmp_path: Path, monkeypatch
):
    import torchvision.models

    model = small_model().eval()
    checkpoint = tmp_path / "flow.pt"
    torch.save(spherical_flow_checkpoint_payload(model), checkpoint)

    original_resnet18 = torchvision.models.resnet18
    calls = []

    def offline_resnet18(*args, **kwargs):
        calls.append(kwargs.get("weights"))
        assert kwargs.get("weights") is None
        return original_resnet18(weights=None)

    monkeypatch.setattr(torchvision.models, "resnet18", offline_resnet18)
    loaded, transform, payload = load_spherical_flow_checkpoint(checkpoint, "cpu")
    assert calls == [None]
    assert payload["architecture"] == "resnet18-spherical-flow-v1"
    assert transform is not None
    for expected, actual in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(expected, actual)
