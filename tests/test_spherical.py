import math

import torch

from geoai.coordinates import EARTH_RADIUS_KM
from geoai.spherical import (
    angular_distance,
    geodesic_path_and_velocity,
    project_tangent,
    project_to_sphere,
    sample_uniform_sphere,
    sphere_expmap,
    sphere_logmap,
    spherical_energy_score,
    spherical_medoid,
)


def test_uniform_samples_have_unit_norm():
    samples = sample_uniform_sphere((1000,), "cpu", torch.float32, torch.Generator().manual_seed(3))
    assert torch.allclose(samples.norm(dim=-1), torch.ones(1000), atol=1e-6)


def test_tangent_projection_is_orthogonal_to_base_point():
    base = project_to_sphere(torch.randn(16, 3))
    tangent = project_tangent(base, torch.randn(16, 3))
    assert torch.allclose((base * tangent).sum(dim=-1), torch.zeros(16), atol=1e-6)


def test_expmap_outputs_remain_on_sphere():
    base = sample_uniform_sphere((16,), "cpu", torch.float32)
    velocity = project_tangent(base, torch.randn_like(base) * 4)
    result = sphere_expmap(base, velocity)
    assert torch.isfinite(result).all()
    assert torch.allclose(result.norm(dim=-1), torch.ones(16), atol=1e-6)


def test_expmap_of_logmap_recovers_non_antipodal_target():
    base = project_to_sphere(torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 0.5]]))
    target = project_to_sphere(torch.tensor([[3.0, -1.0, 2.0], [0.2, 2.0, -1.0]]))
    recovered = sphere_expmap(base, sphere_logmap(base, target))
    assert torch.allclose(recovered, target, atol=2e-6)


def test_geodesic_path_has_correct_endpoints():
    start = project_to_sphere(torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 0.5]]))
    target = project_to_sphere(torch.tensor([[3.0, -1.0, 2.0], [0.2, 2.0, -1.0]]))
    at_start, _ = geodesic_path_and_velocity(start, target, torch.zeros(2))
    at_target, _ = geodesic_path_and_velocity(start, target, torch.ones(2))
    assert torch.allclose(at_start, start, atol=1e-6)
    assert torch.allclose(at_target, target, atol=2e-6)


def test_geodesic_velocity_matches_finite_difference_and_is_tangent():
    start = project_to_sphere(torch.tensor([[1.0, 2.0, 3.0], [-1.0, 1.0, 0.5]]))
    target = project_to_sphere(torch.tensor([[3.0, -1.0, 2.0], [0.2, 2.0, -1.0]]))
    path_time = torch.tensor([0.25, 0.65])
    point, velocity = geodesic_path_and_velocity(start, target, path_time)
    step = 1e-3
    plus, _ = geodesic_path_and_velocity(start, target, path_time + step)
    minus, _ = geodesic_path_and_velocity(start, target, path_time - step)
    finite_difference = (plus - minus) / (2 * step)
    assert torch.allclose(velocity, finite_difference, atol=2e-4, rtol=2e-4)
    assert torch.allclose((point * velocity).sum(dim=-1), torch.zeros(2), atol=1e-6)


def test_near_identical_and_antipodal_paths_are_finite():
    start = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    target = torch.tensor([[1.0, 1e-9, 0.0], [0.0, -1.0, 0.0]])
    point, velocity = geodesic_path_and_velocity(start, target, torch.tensor([0.5, 0.5]))
    assert torch.isfinite(point).all()
    assert torch.isfinite(velocity).all()
    assert torch.allclose(point.norm(dim=-1), torch.ones(2), atol=1e-6)
    assert torch.allclose(velocity[0], torch.zeros(3), atol=1e-6)


def test_spherical_medoid_is_a_sample_and_energy_score_has_expected_values():
    east = torch.tensor([1.0, 0.0, 0.0])
    north = torch.tensor([0.0, 1.0, 0.0])
    samples = torch.stack((east, east, north))
    medoid = spherical_medoid(samples)
    assert torch.equal(medoid, east)
    assert spherical_energy_score(east.repeat(4, 1), east).item() == 0.0

    bimodal = torch.stack((east, -east))
    expected = 0.25 * math.pi * EARTH_RADIUS_KM
    assert abs(spherical_energy_score(bimodal, east).item() - expected) < 1e-3
    assert torch.allclose(angular_distance(east, north), torch.tensor(math.pi / 2), atol=1e-6)


def test_angular_distance_broadcasts_one_target_across_samples():
    samples = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    target = torch.tensor([1.0, 0.0, 0.0])
    distances = angular_distance(samples, target)
    assert torch.allclose(distances, torch.tensor([0.0, math.pi / 2]), atol=1e-6)
