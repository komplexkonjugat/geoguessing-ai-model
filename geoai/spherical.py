from __future__ import annotations

import math

import torch

from .coordinates import EARTH_RADIUS_KM


def _manifold_float(x: torch.Tensor) -> torch.Tensor:
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.float()
    return x


def _orthogonal_unit(x: torch.Tensor) -> torch.Tensor:
    """Choose a deterministic unit tangent for degenerate antipodal pairs."""
    axis_index = x.abs().argmin(dim=-1)
    axis = torch.nn.functional.one_hot(axis_index, num_classes=3).to(dtype=x.dtype, device=x.device)
    tangent = torch.cross(x, axis, dim=-1)
    return tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)


def _as_scalar_field(value: torch.Tensor | float, reference: torch.Tensor) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if result.ndim == reference.ndim - 1:
        result = result.unsqueeze(-1)
    return result


def sample_uniform_sphere(
    shape: int | tuple[int, ...] | torch.Size,
    device: torch.device | str,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample ``shape`` independent points uniformly from S2."""
    if isinstance(shape, int):
        shape = (shape,)
    values = torch.randn((*tuple(shape), 3), device=device, dtype=dtype, generator=generator)
    return project_to_sphere(values)


def project_to_sphere(x: torch.Tensor) -> torch.Tensor:
    """Normalize ambient vectors, mapping an exact zero to a fixed finite point."""
    x = _manifold_float(x)
    norm = x.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(x)
    fallback[..., 0] = 1
    return torch.where(norm > torch.finfo(x.dtype).tiny, x / norm.clamp_min(torch.finfo(x.dtype).tiny), fallback)


def project_tangent(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Project ambient vectors into the tangent space at x without normalizing them."""
    base = project_to_sphere(x)
    ambient = _manifold_float(v)
    return ambient - (ambient * base).sum(dim=-1, keepdim=True) * base


def sphere_expmap(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Apply the S2 exponential map with a stable zero-velocity limit."""
    base = project_to_sphere(x)
    tangent = project_tangent(base, v)
    norm = tangent.norm(dim=-1, keepdim=True)
    sinc = torch.sinc(norm / math.pi)
    result = torch.cos(norm) * base + sinc * tangent
    return project_to_sphere(result)


def sphere_logmap(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return a shortest tangent from x to y, with a finite antipodal convention."""
    base = project_to_sphere(x)
    target = project_to_sphere(y)
    dot = (base * target).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    residual = target - dot * base
    sine = residual.norm(dim=-1, keepdim=True)
    theta = torch.atan2(sine, dot)
    ordinary = residual / sine.clamp_min(torch.finfo(base.dtype).tiny)
    direction = torch.where(sine > 1e-7, ordinary, _orthogonal_unit(base))
    result = theta * direction
    return torch.where(theta < 1e-7, torch.zeros_like(result), result)


def geodesic_path_and_velocity(
    z: torch.Tensor,
    y: torch.Tensor,
    s: torch.Tensor | float,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the shortest z-to-y geodesic and its derivative in path time s."""
    start = project_to_sphere(z)
    target = project_to_sphere(y)
    raw_dot = (start * target).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    dot = raw_dot.clamp(-1.0 + eps, 1.0 - eps)
    theta = torch.acos(dot)
    residual = target - dot * start
    residual_norm = residual.norm(dim=-1, keepdim=True)
    direction = residual / residual_norm.clamp_min(torch.finfo(start.dtype).tiny)

    identical = raw_dot > 1.0 - 1e-7
    antipodal = raw_dot < -1.0 + 1e-7
    degenerate = identical | antipodal | (residual_norm <= 1e-7)
    direction = torch.where(degenerate.expand_as(direction), _orthogonal_unit(start), direction)
    theta = torch.where(identical, torch.zeros_like(theta), theta)
    theta = torch.where(antipodal, torch.full_like(theta, math.pi), theta)
    path_time = _as_scalar_field(s, start)
    angle = path_time * theta
    point = torch.cos(angle) * start + torch.sin(angle) * direction
    velocity = theta * (-torch.sin(angle) * start + torch.cos(angle) * direction)
    point = torch.where(identical.expand_as(point), start, point)
    velocity = torch.where(identical.expand_as(velocity), torch.zeros_like(velocity), velocity)
    return project_to_sphere(point), project_tangent(point, velocity)


def angular_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Great-circle angular distance in radians with broadcast batch dimensions."""
    first = project_to_sphere(x)
    second = project_to_sphere(y)
    first, second = torch.broadcast_tensors(first, second)
    dot = (first * second).sum(dim=-1).clamp(-1.0, 1.0)
    cross_norm = torch.cross(first, second, dim=-1).norm(dim=-1)
    return torch.atan2(cross_norm, dot)


def spherical_medoid(samples: torch.Tensor) -> torch.Tensor:
    """Select the sample minimizing total pairwise great-circle distance."""
    if samples.ndim < 2 or samples.shape[-1] != 3 or samples.shape[-2] < 1:
        raise ValueError("samples must have shape [..., sample_count, 3] with at least one sample")
    points = project_to_sphere(samples)
    pairwise = angular_distance(points.unsqueeze(-2), points.unsqueeze(-3))
    index = pairwise.sum(dim=-1).argmin(dim=-1)
    gather_index = index[..., None, None].expand(*index.shape, 1, 3)
    return torch.gather(samples, dim=-2, index=gather_index).squeeze(-2)


def spherical_energy_score(samples: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Empirical spherical energy score in kilometres."""
    if samples.ndim < 2 or samples.shape[-1] != 3 or samples.shape[-2] < 1:
        raise ValueError("samples must have shape [..., sample_count, 3] with at least one sample")
    points = project_to_sphere(samples)
    truth = project_to_sphere(target)
    observation_term = angular_distance(points, truth.unsqueeze(-2)).mean(dim=-1)
    pairwise_term = angular_distance(points.unsqueeze(-2), points.unsqueeze(-3)).mean(dim=(-2, -1))
    return EARTH_RADIUS_KM * (observation_term - 0.5 * pairwise_term)
