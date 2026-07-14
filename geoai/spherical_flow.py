from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from .model import letterbox
from .spherical import (
    geodesic_path_and_velocity,
    project_tangent,
    project_to_sphere,
    sample_uniform_sphere,
    sphere_expmap,
)

SPHERICAL_FLOW_ARCHITECTURE = "resnet18-spherical-flow-v1"


def spherical_flow_image_transforms():
    """Match the repository's ResNet transforms without constructing or downloading a model."""
    from torchvision import transforms
    from torchvision.models import ResNet18_Weights

    weights = ResNet18_Weights.DEFAULT
    evaluation_transform = transforms.Compose(
        [
            transforms.Lambda(letterbox),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ]
    )
    training_transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(3)], p=0.15),
            transforms.Lambda(letterbox),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.12)),
        ]
    )
    return training_transform, evaluation_transform


@dataclass(frozen=True)
class SphericalFlowConfig:
    hidden_dim: int = 256
    blocks: int = 4
    time_embedding_dim: int = 64
    image_embedding_dim: int = 512

    def __post_init__(self) -> None:
        if self.hidden_dim < 1 or self.blocks < 1 or self.time_embedding_dim < 2:
            raise ValueError("hidden_dim and blocks must be positive, and time_embedding_dim must be at least 2")
        if self.image_embedding_dim != 512:
            raise ValueError("ResNet-18 spherical flow requires a 512-dimensional image embedding")


class FourierTimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension
        frequency_count = dimension // 2
        frequencies = 2.0 * torch.pi * torch.logspace(0, 3, frequency_count, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        if s.ndim == 1:
            s = s.unsqueeze(-1)
        angles = s.float() * self.frequencies
        result = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        if self.dimension % 2:
            result = torch.cat((result, s.float()), dim=-1)
        return result


class AdaptiveResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.modulation = nn.Linear(hidden_dim, hidden_dim * 2)
        self.input = nn.Linear(hidden_dim, hidden_dim * 2)
        self.output = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, hidden: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.modulation(condition).chunk(2, dim=-1)
        value = self.norm(hidden) * (1 + scale) + shift
        value = self.output(torch.nn.functional.gelu(self.input(torch.nn.functional.gelu(value))))
        return hidden + value


class SphericalFlowModel(nn.Module):
    """Image-conditioned tangent vector field on the unit sphere."""

    def __init__(self, config: SphericalFlowConfig | None = None, *, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        self.config = config or SphericalFlowConfig()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.time_embedding = FourierTimeEmbedding(self.config.time_embedding_dim)
        condition_dim = self.config.image_embedding_dim + self.config.time_embedding_dim
        self.condition_projection = nn.Sequential(
            nn.Linear(condition_dim, self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
        )
        self.point_projection = nn.Linear(3, self.config.hidden_dim)
        self.blocks = nn.ModuleList(
            AdaptiveResidualBlock(self.config.hidden_dim) for _ in range(self.config.blocks)
        )
        self.final_norm = nn.LayerNorm(self.config.hidden_dim)
        self.final = nn.Linear(self.config.hidden_dim, 3)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def velocity(self, x: torch.Tensor, s: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        time_features = self.time_embedding(s)
        condition = self.condition_projection(torch.cat((image_features, time_features), dim=-1))
        hidden = self.point_projection(x)
        for block in self.blocks:
            hidden = block(hidden, condition)
        ambient = self.final(torch.nn.functional.gelu(self.final_norm(hidden)))
        # Projection is deliberately float32 under AMP; velocity magnitude is preserved.
        return project_tangent(x.float(), ambient.float())

    def forward(self, images: torch.Tensor, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.velocity(x, s, self.encode_images(images))

    def flow_parameters(self):
        for name, parameter in self.named_parameters():
            if not name.startswith("encoder."):
                yield parameter


def sample_flow_matching_inputs(
    targets: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
    antipodal_epsilon: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample finite flow-matching path points, resampling ambiguous antipodal starts."""
    targets = project_to_sphere(targets.float())
    batch_size = targets.shape[0]
    noise = sample_uniform_sphere((batch_size,), targets.device, torch.float32, generator)
    for _ in range(100):
        antipodal = (noise * targets).sum(dim=-1) <= -1.0 + antipodal_epsilon
        if not bool(antipodal.any()):
            break
        noise[antipodal] = sample_uniform_sphere(
            (int(antipodal.sum().item()),), targets.device, torch.float32, generator
        )
    else:
        raise RuntimeError("could not sample non-antipodal spherical noise after 100 attempts")
    path_time = torch.rand((batch_size,), device=targets.device, dtype=torch.float32, generator=generator)
    point, target_velocity = geodesic_path_and_velocity(noise, targets, path_time)
    if not bool(torch.isfinite(point).all() and torch.isfinite(target_velocity).all()):
        raise RuntimeError("non-finite spherical flow-matching target")
    return point, path_time, target_velocity


def apply_condition_dropout(
    image_features: torch.Tensor,
    drop_rate: float,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if not 0.0 <= drop_rate <= 1.0:
        raise ValueError("condition drop rate must be between 0 and 1")
    if drop_rate == 0:
        return image_features
    drop = torch.rand(
        (image_features.shape[0], 1), device=image_features.device, dtype=torch.float32, generator=generator
    ) < drop_rate
    return torch.where(drop, torch.zeros_like(image_features), image_features)


def guided_velocity(
    model: SphericalFlowModel,
    x: torch.Tensor,
    s: torch.Tensor,
    image_features: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """Evaluate classifier-free guidance where 1 is conditional and 0 unconditional."""
    if guidance_scale == 1.0:
        return model.velocity(x, s, image_features)
    if guidance_scale == 0.0:
        return model.velocity(x, s, torch.zeros_like(image_features))
    combined_velocity = model.velocity(
        torch.cat((x, x), dim=0),
        torch.cat((s, s), dim=0),
        torch.cat((torch.zeros_like(image_features), image_features), dim=0),
    )
    unconditional, conditional = combined_velocity.chunk(2, dim=0)
    return unconditional + guidance_scale * (conditional - unconditional)


def integrate_spherical_flow(
    velocity_function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    initial: torch.Tensor,
    *,
    steps: int = 80,
) -> torch.Tensor:
    if steps < 1:
        raise ValueError("steps must be positive")
    point = project_to_sphere(initial.float())
    step_size = 1.0 / steps
    for step in range(steps):
        path_time = torch.full(
            (point.shape[0],), step / steps, device=point.device, dtype=torch.float32
        )
        velocity = velocity_function(point, path_time)
        if not bool(torch.isfinite(velocity).all()):
            raise RuntimeError(f"non-finite spherical velocity at integration step {step}")
        point = sphere_expmap(point, step_size * velocity)
    return point


def sample_spherical_flow(
    model: SphericalFlowModel,
    image_features: torch.Tensor,
    *,
    samples: int,
    steps: int = 80,
    guidance_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate a vectorized [image, sample, xyz] batch from cached image features."""
    if samples < 1:
        raise ValueError("samples must be positive")
    batch_size = image_features.shape[0]
    initial = sample_uniform_sphere(
        (batch_size, samples), image_features.device, torch.float32, generator
    ).reshape(batch_size * samples, 3)
    repeated_features = image_features.repeat_interleave(samples, dim=0)

    def field(point: torch.Tensor, path_time: torch.Tensor) -> torch.Tensor:
        return guided_velocity(model, point, path_time, repeated_features, guidance_scale)

    result = integrate_spherical_flow(field, initial, steps=steps)
    return result.reshape(batch_size, samples, 3)


def spherical_flow_checkpoint_payload(model: SphericalFlowModel, **metadata) -> dict:
    payload = {
        **metadata,
        "architecture": SPHERICAL_FLOW_ARCHITECTURE,
        "model_config": asdict(model.config),
        "state_dict": model.state_dict(),
    }
    return payload


def load_spherical_flow_checkpoint(path: Path, device: str | torch.device):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("architecture") != SPHERICAL_FLOW_ARCHITECTURE:
        raise ValueError(
            f"Unsupported spherical-flow checkpoint architecture: {payload.get('architecture')!r}"
        )
    config = SphericalFlowConfig(**payload["model_config"])
    # Inference must be fully offline: state_dict supplies every encoder weight.
    model = SphericalFlowModel(config, pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    _, evaluation_transform = spherical_flow_image_transforms()
    return model, evaluation_transform, payload
