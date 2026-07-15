from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .model import MODEL_IMAGE_SIZE, letterbox, letterbox_content_box, load_checkpoint


def _viridis_overlay(mask: Image.Image) -> Image.Image:
    """Map activation to Viridis hue with constant opacity across the image."""
    import numpy as np
    from matplotlib import colormaps

    values = np.asarray(mask, dtype=np.float32) / 255.0
    rgba = (colormaps["viridis"](values) * 255).astype("uint8")
    rgba[..., 3] = round(0.55 * 255)
    return Image.fromarray(rgba, mode="RGBA")


def overlay_heatmap(image: Image.Image, heatmap) -> Image.Image:
    """Blend a Viridis-normalized 2D heatmap over the model input image."""
    import numpy as np

    values = (heatmap * 255).clip(0, 255).astype("uint8")
    mask = Image.fromarray(values, mode="L").resize(image.size, Image.Resampling.BILINEAR)
    return Image.alpha_composite(image.convert("RGBA"), _viridis_overlay(mask)).convert("RGB")


def overlay_heatmap_on_source(source: Image.Image, heatmap) -> Image.Image:
    """Project a letterboxed full-frame Grad-CAM back onto the source image."""
    result = source.convert("RGB").copy()
    left, top, right, bottom = letterbox_content_box(source)
    import numpy as np

    mask = Image.fromarray((heatmap * 255).clip(0, 255).astype("uint8"), mode="L")
    mask = mask.crop((left, top, right, bottom)).resize(result.size, Image.Resampling.BILINEAR)
    return Image.alpha_composite(result.convert("RGBA"), _viridis_overlay(mask)).convert("RGB")


def tensor_from_model_view(image: Image.Image, transform):
    """Normalise an already cropped model view without resizing/cropping it again."""
    from torchvision.transforms import functional as functions

    normalizer = transform
    if not hasattr(normalizer, "mean"):
        normalizer = next(
            (step for step in reversed(transform.transforms) if hasattr(step, "mean") and hasattr(step, "std")), None
        )
    if normalizer is None:
        raise ValueError("The model transform does not contain image normalization values.")
    return functions.normalize(functions.to_tensor(image), mean=normalizer.mean, std=normalizer.std)


def fit_panel(image: Image.Image, width: int, height: int) -> Image.Image:
    canvas = Image.new("RGB", (width, height), "#132036")
    preview = image.copy()
    preview.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas.paste(preview, ((width - preview.width) // 2, (height - preview.height) // 2))
    return canvas


def render_explanation_panel(
    original: Image.Image,
    model_image: Image.Image,
    heatmap_image: Image.Image,
    countries: list[str],
    probabilities: list[float],
    target_country: str,
    actual_country: str | None,
    panel_size: int,
) -> Image.Image:
    """Render a large, shareable visual explanation panel from local image data."""
    margin, header, footer, gap = 36, 126, 166, 20
    width = panel_size * 3 + margin * 2 + gap * 2
    height = header + panel_size + footer + margin * 2
    canvas = Image.new("RGB", (width, height), "#0b1220")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=24)
    text_font = ImageFont.load_default(size=18)
    small_font = ImageFont.load_default(size=15)

    target_confidence = probabilities[countries.index(target_country)]
    status = f"correct · actual {actual_country}" if actual_country == target_country else (
        f"incorrect · actual {actual_country}" if actual_country else "prediction only"
    )
    draw.text((margin, margin), f"GeoAI visual explanation · {target_country} {target_confidence:.1%}", fill="#f8fafc", font=title_font)
    draw.text((margin, margin + 38), status, fill="#60a5fa" if actual_country == target_country else "#fbbf24", font=text_font)

    panels = [
        ("Source image", fit_panel(original.convert("RGB"), panel_size, panel_size)),
        ("Model input crop", model_image.resize((panel_size, panel_size), Image.Resampling.NEAREST)),
        ("Grad-CAM on full source", fit_panel(heatmap_image, panel_size, panel_size)),
    ]
    top = header + margin
    for index, (label, image) in enumerate(panels):
        left = margin + index * (panel_size + gap)
        draw.rounded_rectangle((left, top - 28, left + panel_size, top + panel_size), radius=12, fill="#132036")
        draw.text((left + 12, top - 21), label, fill="#cbd5e1", font=small_font)
        canvas.paste(image, (left, top))

    bar_top = top + panel_size + 38
    ranked = sorted(zip(countries, probabilities), key=lambda item: item[1], reverse=True)[:3]
    bar_width = width - margin * 2 - 150
    for index, (country, probability) in enumerate(ranked):
        y = bar_top + index * 34
        colour = "#f97316" if country == target_country else "#38bdf8"
        draw.text((margin, y), country, fill="#e2e8f0", font=text_font)
        draw.rounded_rectangle((margin + 52, y + 3, margin + 52 + bar_width, y + 22), radius=8, fill="#1e293b")
        draw.rounded_rectangle((margin + 52, y + 3, margin + 52 + int(bar_width * probability), y + 22), radius=8, fill=colour)
        draw.text((margin + 65 + bar_width, y), f"{probability:.1%}", fill="#e2e8f0", font=text_font)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a Grad-CAM country-prediction heatmap for a local image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-country", help="ISO country code to explain; defaults to the top prediction")
    parser.add_argument("--actual-country", help="known ISO country code to display in the visualisation")
    parser.add_argument("--panel-size", type=int, default=512, help="pixel size of each visual panel")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model, transform, countries = load_checkpoint(Path(args.checkpoint), device)
    if args.target_country and args.target_country not in countries:
        raise SystemExit(f"Target country must be one of: {', '.join(countries)}")

    activations = None
    gradients = None

    def capture_activations(_module, _inputs, output):
        nonlocal activations
        activations = output
        output.register_hook(capture_gradients)

    def capture_gradients(gradient):
        nonlocal gradients
        gradients = gradient

    hook = model.layer4.register_forward_hook(capture_activations)
    try:
        with Image.open(args.image) as opened:
            original = opened.convert("RGB")
            image = letterbox(original)
        tensor = tensor_from_model_view(image, transform).unsqueeze(0).to(device)
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        target_index = countries.index(args.target_country) if args.target_country else int(logits.argmax(dim=1).item())
        model.zero_grad(set_to_none=True)
        logits[0, target_index].backward()
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture the ResNet feature map.")
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        hook.remove()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    panel = render_explanation_panel(
        original,
        image,
        overlay_heatmap_on_source(original, cam),
        countries,
        probabilities.detach().cpu().tolist(),
        countries[target_index],
        args.actual_country,
        args.panel_size,
    )
    panel.save(output)
    print(f"explained={countries[target_index]} confidence={float(probabilities[target_index].detach()):.3%}")
    print(f"wrote explanation panel to {output}")


if __name__ == "__main__":
    main()
