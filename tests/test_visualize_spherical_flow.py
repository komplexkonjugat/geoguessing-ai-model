import base64
from io import BytesIO
import math
from pathlib import Path
import threading
from urllib.request import urlopen

from PIL import Image
import pytest
import torch

from geoai.spherical import project_tangent, sphere_expmap
from geoai.visualize_spherical_flow import (
    build_flow_visualization,
    decode_image,
    density_grid,
    discover_checkpoints,
    fibonacci_sphere,
    resolve_checkpoint,
    scalable_spherical_medoid,
    spherical_kde_log_density,
    spherical_sigma_contours,
    traced_particle_indices,
    VisualizationApplication,
    VisualizationServer,
)


def test_fibonacci_sphere_is_deterministic_and_unit_length():
    first = fibonacci_sphere(64, device=torch.device("cpu"))
    second = fibonacci_sphere(64, device=torch.device("cpu"))

    assert torch.equal(first, second)
    assert torch.allclose(first.norm(dim=-1), torch.ones(64), atol=1e-6)
    assert first[:, 2].min() < -0.9
    assert first[:, 2].max() > 0.9


def test_spherical_kde_is_normalized_and_peaks_near_samples():
    samples = torch.tensor([[[1.0, 0.0, 0.0]]] * 2)
    grid = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    density = spherical_kde_log_density(samples, grid, concentration=20.0)

    assert density.shape == (2, 2)
    assert torch.isfinite(density).all()
    assert torch.all(density[:, 0] > density[:, 1])
    expected_peak = math.log(20.0 / (4.0 * math.pi * math.sinh(20.0))) + 20.0
    assert density[0, 0].item() == pytest.approx(expected_peak, abs=1e-5)


def test_spherical_kde_batches_particles_without_changing_result():
    generator = torch.Generator().manual_seed(4)
    states = torch.nn.functional.normalize(torch.randn(2, 17, 3, generator=generator), dim=-1)
    grid = fibonacci_sphere(21, device=torch.device("cpu"))
    unbatched = spherical_kde_log_density(states, grid, 9.0, sample_batch_size=100)
    batched = spherical_kde_log_density(states, grid, 9.0, sample_batch_size=4)
    assert torch.allclose(unbatched, batched, atol=1e-6)


def test_traced_particle_selection_starts_with_medoid_and_is_stable():
    first = traced_particle_indices(20, 7, 6, 13, device=torch.device("cpu"))
    second = traced_particle_indices(20, 7, 9, 13, device=torch.device("cpu"))

    assert first[0].item() == 7
    assert torch.equal(first, second[:6])
    assert len(first.unique()) == 6
    with pytest.raises(ValueError, match="total particle"):
        traced_particle_indices(20, 7, 21, 13, device=torch.device("cpu"))


def test_sigma_contours_are_hidden_for_uniform_sphere():
    states = fibonacci_sphere(1000, device=torch.device("cpu")).unsqueeze(0)
    contours, resultant_lengths = spherical_sigma_contours(states, contour_points=24)

    assert contours == [[None, None, None]]
    assert resultant_lengths[0] < 0.01


def test_sigma_contours_are_unit_spherical_ellipses_for_concentrated_samples():
    generator = torch.Generator().manual_seed(31)
    center = torch.tensor([[1.0, 0.0, 0.0]])
    tangents = torch.zeros(512, 3)
    tangents[:, 1] = 0.08 * torch.randn(512, generator=generator)
    tangents[:, 2] = 0.16 * torch.randn(512, generator=generator)
    samples = sphere_expmap(center.expand(512, -1), tangents).unsqueeze(0)
    contours, resultant_lengths = spherical_sigma_contours(samples, contour_points=32)

    assert resultant_lengths[0] > 0.9
    assert all(contour is not None for contour in contours[0])
    for contour in contours[0]:
        points = torch.tensor(contour)
        assert points.shape == (32, 3)
        assert torch.allclose(points.norm(dim=-1), torch.ones(32), atol=1e-6)


def test_flow_visualization_records_every_state_and_conditioned_field():
    class FeatureField:
        def velocity(self, point, _path_time, features):
            return project_tangent(point, features[:, :3])

    result = build_flow_visualization(
        FeatureField(),
        torch.tensor([[0.0, 0.7, 0.3]]),
        samples=16,
        steps=2,
        traced_particles=4,
        guidance_scale=1.0,
        seed=13,
        kde_concentration=12.0,
        field_point_count=64,
        density_latitude_count=8,
        density_longitude_count=12,
    )

    assert len(result["frames"]) == 3
    assert result["grid"]["density_shape"] == [8, 12]
    assert len(result["grid"]["field_points"]) == 64
    assert len(result["frames"][0]["log_density"]) == 96
    assert len(result["frames"][0]["field"]) == 64
    assert "particles" not in result["frames"][0]
    assert len(result["frames"][0]["sigma_contours"]) == 3
    assert result["frames"][0]["time"] == 0.0
    assert result["frames"][-1]["time"] == 1.0
    assert len(result["endpoint"]["trajectory"]) == 3
    assert result["sampling"]["traced_particles"] == 4
    assert len(result["traces"]["particle_indices"]) == 4
    assert len(result["traces"]["trajectories"]) == 4
    assert all(len(trajectory) == 3 for trajectory in result["traces"]["trajectories"])
    assert result["traces"]["particle_indices"][0] == result["endpoint"]["representative_particle"]
    final_traces = torch.tensor(result["traces"]["trajectories"])[:, -1]
    assert torch.allclose(final_traces.norm(dim=-1), torch.ones(4), atol=1e-6)
    assert result["scales"]["field_speed"][1] > 0


def test_flow_visualization_supports_more_than_old_particle_limit():
    class ZeroField:
        def velocity(self, point, _path_time, _features):
            return torch.zeros_like(point)

    result = build_flow_visualization(
        ZeroField(),
        torch.zeros(1, 3),
        samples=2050,
        steps=1,
        guidance_scale=1.0,
        seed=19,
        kde_concentration=8.0,
        field_point_count=64,
        density_latitude_count=4,
        density_longitude_count=8,
    )

    assert result["sampling"]["samples"] == 2050
    assert result["sampling"]["density_particles"] == 2050
    assert "display_particles" not in result["sampling"]
    assert "particles" not in result["frames"][0]
    assert result["endpoint"]["medoid_approximate"] is True
    assert result["endpoint"]["medoid_candidates"] == 1024


def test_scalable_medoid_uses_exact_path_for_small_ensembles():
    samples = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    medoid, index, approximate, candidates = scalable_spherical_medoid(samples)
    assert index == 0
    assert torch.allclose(medoid, torch.tensor([1.0, 0.0, 0.0]))
    assert approximate is False
    assert candidates == 3


def test_density_grid_matches_renderer_shape_and_unit_sphere():
    grid = density_grid(7, 11, device=torch.device("cpu"))
    assert grid.shape == (77, 3)
    assert torch.allclose(grid.norm(dim=-1), torch.ones(77), atol=1e-6)


def test_checkpoint_discovery_and_resolution_stay_inside_root(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    flow = artifacts / "best-flow.pt"
    flow.write_bytes(b"checkpoint")
    (artifacts / "notes.txt").write_text("not a checkpoint", encoding="utf-8")
    outside = tmp_path.parent / f"{tmp_path.name}-outside-flow.pt"
    outside.write_bytes(b"checkpoint")
    try:
        assert discover_checkpoints(tmp_path) == ["artifacts/best-flow.pt"]
        assert resolve_checkpoint(tmp_path, "artifacts/best-flow.pt") == flow.resolve()
        with pytest.raises(ValueError, match="inside"):
            resolve_checkpoint(tmp_path, str(outside))
    finally:
        outside.unlink(missing_ok=True)


def test_decode_image_accepts_data_url_and_rejects_invalid_data():
    buffer = BytesIO()
    Image.new("RGB", (4, 3), (20, 40, 60)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    image = decode_image(f"data:image/png;base64,{encoded}")
    assert image.mode == "RGB"
    assert image.size == (4, 3)
    with pytest.raises(ValueError, match="base64"):
        decode_image("not base64!")


def test_local_server_exposes_health_and_static_application(tmp_path: Path):
    application = VisualizationApplication(tmp_path, torch.device("cpu"))
    server = VisualizationServer(("127.0.0.1", 0), application)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = "127.0.0.1", server.server_port
    try:
        with urlopen(f"http://{host}:{port}/api/health", timeout=2) as response:
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("application/json")
            assert b'"device":"cpu"' in response.read()
        with urlopen(f"http://{host}:{port}/", timeout=2) as response:
            assert response.status == 200
            assert b"FLOW ATLAS" in response.read()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
