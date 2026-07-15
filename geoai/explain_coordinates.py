from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .coordinates import haversine_km, vector_to_lat_lon
from .explain import fit_panel, overlay_heatmap_on_source, tensor_from_model_view
from .manifest import read_jsonl
from .model import MODEL_IMAGE_SIZE, letterbox, load_coordinate_checkpoint


def _iter_rings(geometry: dict):
    """Yield polygon rings from a GeoJSON Polygon or MultiPolygon."""
    if geometry.get("type") == "Polygon":
        yield from geometry.get("coordinates", [])
    elif geometry.get("type") == "MultiPolygon":
        for polygon in geometry.get("coordinates", []):
            yield from polygon


def draw_schematic_map(
    actual_lat: float,
    actual_lon: float,
    predicted_lat: float,
    predicted_lon: float,
    size: int,
    boundaries: Path,
    uncertainty_contours: list[tuple[int, list[tuple[float, float]]]] | None = None,
) -> Image.Image:
    """Draw a local equirectangular map and both points without web-map dependencies."""
    points = [(actual_lat, actual_lon), (predicted_lat, predicted_lon)]
    points.extend(point for _, contour in uncertainty_contours or [] for point in contour)
    min_lat, max_lat = min(lat for lat, _ in points), max(lat for lat, _ in points)
    min_lon, max_lon = min(lon for _, lon in points), max(lon for _, lon in points)
    lat_pad, lon_pad = max(1.5, (max_lat - min_lat) * 0.45), max(2.0, (max_lon - min_lon) * 0.45)
    min_lat, max_lat = max(-90, min_lat - lat_pad), min(90, max_lat + lat_pad)
    min_lon, max_lon = max(-180, min_lon - lon_pad), min(180, max_lon + lon_pad)

    canvas = Image.new("RGB", (size, size), "#b8def1")
    draw = ImageDraw.Draw(canvas)

    def project(lat: float, lon: float) -> tuple[float, float]:
        x = (lon - min_lon) / (max_lon - min_lon) * size
        y = (max_lat - lat) / (max_lat - min_lat) * size
        return x, y

    for value in range(int(min_lon // 5) * 5, int(max_lon // 5 + 1) * 5 + 1, 5):
        x, _ = project(min_lat, value)
        draw.line((x, 0, x, size), fill="#8dbfd8", width=1)
    for value in range(int(min_lat // 5) * 5, int(max_lat // 5 + 1) * 5 + 1, 5):
        _, y = project(value, min_lon)
        draw.line((0, y, size, y), fill="#8dbfd8", width=1)

    if boundaries.exists():
        with boundaries.open(encoding="utf-8") as handle:
            features = json.load(handle).get("features", [])
        for feature in features:
            for ring in _iter_rings(feature.get("geometry") or {}):
                mapped = [project(lat, lon) for lon, lat, *_ in ring]
                if len(mapped) > 2:
                    draw.polygon(mapped, fill="#dbe8cc", outline="#5e7558", width=1)

    contour_colors = {1: "#482878", 2: "#31688e", 3: "#1f9e89"}
    for sigma, contour in reversed(uncertainty_contours or []):
        mapped = [project(*point) for point in contour]
        if len(mapped) > 2:
            draw.line(mapped + [mapped[0]], fill=contour_colors[sigma], width=max(2, size // 140))

    if uncertainty_contours:
        legend_width = max(68, size // 5)
        legend_height = max(54, size // 7)
        draw.rounded_rectangle((7, 7, 7 + legend_width, 7 + legend_height), radius=5, fill="#f8fafc")
        for index, sigma in enumerate((1, 2, 3)):
            y = 19 + index * max(14, size // 32)
            draw.line((15, y, 34, y), fill=contour_colors[sigma], width=3)
            draw.text((40, y - 6), f"{sigma}σ", fill="#172033", font=ImageFont.load_default(size=12))

    actual = project(actual_lat, actual_lon)
    predicted = project(predicted_lat, predicted_lon)
    draw.line((*actual, *predicted), fill="#3c4050", width=3)
    radius = max(7, size // 45)
    draw.ellipse((actual[0] - radius, actual[1] - radius, actual[0] + radius, actual[1] + radius), fill="#1f9e89", outline="white", width=2)
    draw.line((predicted[0] - radius, predicted[1] - radius, predicted[0] + radius, predicted[1] + radius), fill="#482878", width=4)
    draw.line((predicted[0] - radius, predicted[1] + radius, predicted[0] + radius, predicted[1] - radius), fill="#482878", width=4)
    return canvas


def _world_pixel(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    """Convert latitude/longitude to Web Mercator pixels at a slippy-map zoom."""
    scale = 256 * (2**zoom)
    latitude = max(-85.05112878, min(85.05112878, lat))
    x = (lon + 180) / 360 * scale
    y = (1 - math.asinh(math.tan(math.radians(latitude))) / math.pi) / 2 * scale
    return x, y


def _map_zoom(points: list[tuple[float, float]], size: int) -> int:
    """Choose the closest zoom that leaves meaningful context around both pins."""
    for zoom in range(14, 1, -1):
        projected = [_world_pixel(*point, zoom) for point in points]
        width = max(point[0] for point in projected) - min(point[0] for point in projected)
        height = max(point[1] for point in projected) - min(point[1] for point in projected)
        if max(width, height) * 1.7 + 70 <= size:
            return zoom
    return 2


def _get_osm_tile(zoom: int, x: int, y: int, cache_dir: Path) -> Image.Image:
    """Fetch one OSM Standard tile once and retain it in a local cache."""
    world_tiles = 2**zoom
    x %= world_tiles
    if y < 0 or y >= world_tiles:
        return Image.new("RGB", (256, 256), "#d8e8f4")
    path = cache_dir / str(zoom) / str(x) / f"{y}.png"
    if path.exists():
        with Image.open(path) as opened:
            return opened.convert("RGB").copy()
    import requests

    response = requests.get(
        f"https://tile.openstreetmap.org/{zoom}/{x}/{y}.png",
        headers={"User-Agent": "GeoDuels-GeoAI/0.1 (local coordinate visualizer)"},
        timeout=20,
    )
    response.raise_for_status()
    tile = Image.open(io.BytesIO(response.content)).convert("RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    tile.save(path)
    # A tiny delay is polite when a new map needs several tiles; cached tiles need no request.
    time.sleep(0.1)
    return tile


def draw_osm_map(
    actual: tuple[float, float],
    predicted: tuple[float, float],
    size: int,
    cache_dir: Path,
    uncertainty_contours: list[tuple[int, list[tuple[float, float]]]] | None = None,
) -> Image.Image:
    """Render a real OpenStreetMap Standard map around actual/predicted locations."""
    points = [actual, predicted]
    points.extend(point for _, contour in uncertainty_contours or [] for point in contour)
    zoom = _map_zoom(points, size)
    actual_px, predicted_px = _world_pixel(*actual, zoom), _world_pixel(*predicted, zoom)
    projected = [_world_pixel(*point, zoom) for point in points]
    center_x = (min(point[0] for point in projected) + max(point[0] for point in projected)) / 2
    center_y = (min(point[1] for point in projected) + max(point[1] for point in projected)) / 2
    left, top = round(center_x - size / 2), round(center_y - size / 2)
    right, bottom = left + size, top + size
    first_tile_x, first_tile_y = math.floor(left / 256), math.floor(top / 256)
    last_tile_x, last_tile_y = math.floor((right - 1) / 256), math.floor((bottom - 1) / 256)
    mosaic = Image.new("RGB", ((last_tile_x - first_tile_x + 1) * 256, (last_tile_y - first_tile_y + 1) * 256))
    for tile_y in range(first_tile_y, last_tile_y + 1):
        for tile_x in range(first_tile_x, last_tile_x + 1):
            tile = _get_osm_tile(zoom, tile_x, tile_y, cache_dir)
            mosaic.paste(tile, ((tile_x - first_tile_x) * 256, (tile_y - first_tile_y) * 256))
    result = mosaic.crop((left - first_tile_x * 256, top - first_tile_y * 256, left - first_tile_x * 256 + size, top - first_tile_y * 256 + size))
    draw = ImageDraw.Draw(result)
    actual_screen = actual_px[0] - left, actual_px[1] - top
    predicted_screen = predicted_px[0] - left, predicted_px[1] - top
    contour_colors = {1: "#482878", 2: "#31688e", 3: "#1f9e89"}
    for sigma, contour in reversed(uncertainty_contours or []):
        mapped = [(_world_pixel(*point, zoom)[0] - left, _world_pixel(*point, zoom)[1] - top) for point in contour]
        if len(mapped) > 2:
            draw.line(mapped + [mapped[0]], fill=contour_colors[sigma], width=max(2, size // 140))
    draw.line((*actual_screen, *predicted_screen), fill="#28344d", width=4)
    radius = max(7, size // 45)
    draw.ellipse((actual_screen[0] - radius, actual_screen[1] - radius, actual_screen[0] + radius, actual_screen[1] + radius), fill="#1f9e89", outline="white", width=2)
    draw.line((predicted_screen[0] - radius, predicted_screen[1] - radius, predicted_screen[0] + radius, predicted_screen[1] + radius), fill="#482878", width=4)
    draw.line((predicted_screen[0] - radius, predicted_screen[1] + radius, predicted_screen[0] + radius, predicted_screen[1] - radius), fill="#482878", width=4)
    if uncertainty_contours:
        draw.rounded_rectangle((7, 7, 92, 67), radius=5, fill="white")
        for index, sigma in enumerate((1, 2, 3)):
            y = 19 + index * 16
            draw.line((15, y, 34, y), fill=contour_colors[sigma], width=3)
            draw.text((40, y - 6), f"{sigma}σ", fill="#172033", font=ImageFont.load_default(size=12))
    draw.rounded_rectangle((7, size - 28, 238, size - 6), radius=5, fill=(255, 255, 255, 210))
    draw.text((12, size - 24), "© OpenStreetMap contributors", fill="#222222", font=ImageFont.load_default(size=13))
    return result


def render_panel(source: Image.Image, heatmap: Image.Image, map_image: Image.Image, actual, predicted, error_km: float) -> Image.Image:
    panel_size, margin, header, gap = 480, 30, 118, 18
    width, height = panel_size * 3 + margin * 2 + gap * 2, header + panel_size + margin
    canvas = Image.new("RGB", (width, height), "#0b1220")
    draw = ImageDraw.Draw(canvas)
    title, body = ImageFont.load_default(size=24), ImageFont.load_default(size=17)
    draw.text((margin, 24), f"Coordinate prediction · {error_km:.0f} km error", font=title, fill="#f8fafc")
    draw.text((margin, 60), f"actual  {actual[0]:.3f}, {actual[1]:.3f}     predicted  {predicted[0]:.3f}, {predicted[1]:.3f}", font=body, fill="#cbd5e1")
    labels = ["Source image", "Grad-CAM: evidence for predicted direction", "Map · green actual, orange predicted"]
    for index, (label, image) in enumerate(zip(labels, [source, heatmap, map_image])):
        left = margin + index * (panel_size + gap)
        draw.text((left, header - 25), label, font=body, fill="#cbd5e1")
        canvas.paste(fit_panel(image, panel_size, panel_size), (left, header))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualise coordinate predictions with Grad-CAM and map pins")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--regions",
        help="Comma-separated region names. Selects one deterministic held-out image per named region instead of random rows.",
    )
    parser.add_argument("--boundaries", default="data/countries.geojson")
    parser.add_argument("--map-style", choices=("osm", "schematic"), default="osm")
    parser.add_argument("--tile-cache", default="data/osm-tile-cache")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import numpy as np
    import torch

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model, transform = load_coordinate_checkpoint(Path(args.checkpoint), device)
    rows = [row for row in read_jsonl(Path(args.manifest)) if row.split == "test" and row.local_path]
    if not rows:
        raise SystemExit("No local test images found in the manifest.")
    if args.regions:
        wanted = [name.strip() for name in args.regions.split(",") if name.strip()]
        by_region = {}
        for row in rows:
            by_region.setdefault(row.region, []).append(row)
        missing = [name for name in wanted if name not in by_region]
        if missing:
            raise SystemExit(f"No held-out images found for: {', '.join(missing)}")
        chooser = random.Random(args.seed)
        chosen = [chooser.choice(by_region[name]) for name in wanted]
    else:
        chosen = random.Random(args.seed).sample(rows, min(args.count, len(rows)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    for index, row in enumerate(chosen, start=1):
        activations = gradients = None

        def capture_activations(_module, _inputs, output):
            nonlocal activations
            activations = output
            output.register_hook(capture_gradients)

        def capture_gradients(gradient):
            nonlocal gradients
            gradients = gradient

        hook = model.layer4.register_forward_hook(capture_activations)
        try:
            with Image.open(row.local_path) as opened:
                source = opened.convert("RGB")
                model_image = letterbox(source)
            tensor = tensor_from_model_view(model_image, transform).unsqueeze(0).to(device)
            raw_output = model(tensor)
            predicted_vector = torch.nn.functional.normalize(raw_output, dim=1)[0]
            predicted = vector_to_lat_lon(*predicted_vector.detach().cpu().tolist())
            # Explain evidence that increases this particular output direction.
            target = (raw_output[0] * predicted_vector.detach()).sum()
            model.zero_grad(set_to_none=True)
            target.backward()
            if activations is None or gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture a feature map.")
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
            cam = torch.nn.functional.interpolate(cam, size=(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), mode="bilinear", align_corners=False)[0, 0]
            cam = cam.detach().cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        finally:
            hook.remove()
        actual = (row.lat, row.lon)
        error_km = haversine_km(*actual, *predicted)
        heatmap = overlay_heatmap_on_source(source, np.asarray(cam))
        if args.map_style == "osm":
            try:
                map_image = draw_osm_map(actual, predicted, 480, Path(args.tile_cache))
            except Exception as error:
                print(f"OpenStreetMap map unavailable ({error}); using local schematic fallback.")
                map_image = draw_schematic_map(*actual, *predicted, 480, Path(args.boundaries))
        else:
            map_image = draw_schematic_map(*actual, *predicted, 480, Path(args.boundaries))
        panel = render_panel(source, heatmap, map_image, actual, predicted, error_km)
        path = output_dir / f"coordinate-example-{index:02d}-{row.image_id}.jpg"
        panel.save(path, quality=94)
        panels.append(panel)
        print(f"{path.name}: actual={actual[0]:.4f},{actual[1]:.4f} predicted={predicted[0]:.4f},{predicted[1]:.4f} error_km={error_km:.1f}")

    contact = Image.new("RGB", (panels[0].width, panels[0].height * len(panels)), "#0b1220")
    for index, panel in enumerate(panels):
        contact.paste(panel, (0, index * panel.height))
    contact_path = output_dir / "coordinate-examples-contact-sheet.jpg"
    contact.save(contact_path, quality=92)
    print(f"wrote contact sheet to {contact_path}")


if __name__ == "__main__":
    main()
