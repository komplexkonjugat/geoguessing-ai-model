from __future__ import annotations

from pathlib import Path

from PIL import Image

MODEL_IMAGE_SIZE = 320


def letterbox(image: Image.Image, size: int = MODEL_IMAGE_SIZE) -> Image.Image:
    """Preserve the complete source frame in a square model input with neutral padding."""
    source = image.convert("RGB")
    width, height = source.size
    scale = min(size / width, size / height)
    resized = source.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), "#132036")
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def letterbox_content_box(image: Image.Image, size: int = MODEL_IMAGE_SIZE) -> tuple[int, int, int, int]:
    """Return the source-content rectangle in the letterboxed model input."""
    width, height = image.size
    scale = min(size / width, size / height)
    resized_width, resized_height = round(width * scale), round(height * scale)
    left, top = (size - resized_width) // 2, (size - resized_height) // 2
    return left, top, left + resized_width, top + resized_height


def training_components(class_count: int):
    """Create the pretrained baseline lazily so collection tools need no GPU packages."""
    import torch.nn as nn
    from torchvision import transforms
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, class_count)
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
    return model, training_transform, evaluation_transform


def coordinate_training_components():
    """Create an ImageNet-pretrained ResNet with a 3D Earth-coordinate output."""
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    model, training_transform, evaluation_transform = training_components(3)
    # The classifier's three logits are repurposed as an x/y/z vector and normalised by the loss.
    return model, training_transform, evaluation_transform


def checkpoint_payload(model, countries: list[str]) -> dict:
    return {"architecture": "resnet18", "countries": countries, "state_dict": model.state_dict()}


def coordinate_checkpoint_payload(model) -> dict:
    return {"architecture": "resnet18-coordinate-vector", "state_dict": model.state_dict()}


def load_checkpoint(path: Path, device: str):
    import torch

    payload = torch.load(path, map_location=device, weights_only=False)
    model, _, transform = training_components(len(payload["countries"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, transform, payload["countries"]


def load_coordinate_checkpoint(path: Path, device: str):
    import torch

    payload = torch.load(path, map_location=device, weights_only=False)
    model, _, transform = coordinate_training_components()
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, transform
