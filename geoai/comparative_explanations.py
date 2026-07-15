from __future__ import annotations

from dataclasses import dataclass
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .coordinates import EARTH_RADIUS_KM, haversine_km, vector_to_lat_lon
from .explain import fit_panel, overlay_heatmap_on_source, tensor_from_model_view
from .explain_coordinates import draw_osm_map, draw_schematic_map
from .model import letterbox
from .spherical import angular_distance, sample_uniform_sphere, sphere_expmap, sphere_logmap, spherical_medoid
from .spherical_flow import guided_velocity


@dataclass
class ExplanationResult:
    panel: Image.Image
    predicted: tuple[float, float]
    error_km: float
    heatmap: Image.Image
    metadata: dict


def select_explanation_rows(rows, *, count: int, seed: int, regions: str | None = None):
    usable = [row for row in rows if row.split == "test" and row.local_path]
    if not usable:
        raise ValueError("No local test images found in the manifest.")
    chooser = random.Random(seed)
    if not regions:
        return chooser.sample(usable, min(count, len(usable)))
    wanted = [name.strip() for name in regions.split(",") if name.strip()]
    by_region = {}
    for row in usable:
        by_region.setdefault(row.region, []).append(row)
    missing = [name for name in wanted if name not in by_region]
    if missing:
        raise ValueError(f"No held-out images found for: {', '.join(missing)}")
    return [chooser.choice(by_region[name]) for name in wanted]


def _map_image(
    actual: tuple[float, float],
    predicted: tuple[float, float],
    *,
    size: int,
    map_style: str,
    boundaries: Path,
    tile_cache: Path,
    uncertainty_contours: list[tuple[int, list[tuple[float, float]]]] | None = None,
) -> Image.Image:
    if map_style == "schematic":
        return draw_schematic_map(
            *actual,
            *predicted,
            size,
            boundaries,
            uncertainty_contours=uncertainty_contours,
        )
    try:
        return draw_osm_map(
            actual,
            predicted,
            size,
            tile_cache,
            uncertainty_contours=uncertainty_contours,
        )
    except Exception as error:
        print(f"OpenStreetMap map unavailable ({error}); using local schematic fallback.")
        return draw_schematic_map(
            *actual,
            *predicted,
            size,
            boundaries,
            uncertainty_contours=uncertainty_contours,
        )


def _flow_uncertainty_ellipses(generated, medoid):
    """Return 1/2/3-sigma covariance ellipses in geographic coordinates."""
    import math
    import numpy as np
    import torch

    latitude, longitude = vector_to_lat_lon(*medoid.detach().cpu().tolist())
    phi, lam = math.radians(latitude), math.radians(longitude)
    east = torch.tensor((-math.sin(lam), math.cos(lam), 0.0), device=medoid.device, dtype=medoid.dtype)
    north = torch.tensor(
        (-math.sin(phi) * math.cos(lam), -math.sin(phi) * math.sin(lam), math.cos(phi)),
        device=medoid.device,
        dtype=medoid.dtype,
    )
    tangents = sphere_logmap(medoid.expand_as(generated), generated)
    offsets = torch.stack(((tangents * east).sum(dim=-1), (tangents * north).sum(dim=-1)), dim=-1)
    values = offsets.detach().cpu().numpy()
    covariance = np.cov(values, rowvar=False) if len(values) > 1 else np.zeros((2, 2))
    covariance = np.nan_to_num(np.atleast_2d(covariance), nan=0.0, posinf=0.0, neginf=0.0)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    angles = np.linspace(0.0, 2.0 * math.pi, 129)
    unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
    contours = []
    for sigma in (1, 2, 3):
        local = (unit_circle * (sigma * np.sqrt(eigenvalues))) @ eigenvectors.T
        tangent = torch.as_tensor(local, device=medoid.device, dtype=medoid.dtype)
        ambient = tangent[:, :1] * east + tangent[:, 1:] * north
        points = sphere_expmap(medoid.expand(len(ambient), -1), ambient).detach().cpu().tolist()
        contours.append((sigma, [vector_to_lat_lon(*point) for point in points]))
    semiaxes_km = sorted((float(value) ** 0.5 * EARTH_RADIUS_KM for value in eigenvalues), reverse=True)
    return contours, {
        "uncertainty_semimajor_km": semiaxes_km[0],
        "uncertainty_semiminor_km": semiaxes_km[1],
    }


def render_model_panel(
    source: Image.Image,
    heatmap: Image.Image,
    map_image: Image.Image,
    *,
    model_name: str,
    attribution_label: str,
    actual: tuple[float, float],
    predicted: tuple[float, float],
    error_km: float,
    detail: str,
    panel_size: int,
) -> Image.Image:
    margin, header, gap = 30, 142, 18
    width = panel_size * 3 + margin * 2 + gap * 2
    height = header + panel_size + margin
    canvas = Image.new("RGB", (width, height), "#0b1220")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=24)
    body_font = ImageFont.load_default(size=16)
    small_font = ImageFont.load_default(size=14)
    draw.text((margin, 20), f"{model_name} | {error_km:.0f} km error", font=title_font, fill="#f8fafc")
    draw.text(
        (margin, 56),
        f"actual {actual[0]:.3f}, {actual[1]:.3f} | predicted {predicted[0]:.3f}, {predicted[1]:.3f}",
        font=body_font,
        fill="#cbd5e1",
    )
    draw.text((margin, 82), detail, font=small_font, fill="#94a3b8")
    labels = ("Source image", attribution_label, "Map | teal actual, purple predicted")
    for index, (label, image) in enumerate(zip(labels, (source, heatmap, map_image))):
        left = margin + index * (panel_size + gap)
        draw.text((left, header - 24), label, font=small_font, fill="#cbd5e1")
        canvas.paste(fit_panel(image, panel_size, panel_size), (left, header))
    return canvas


def explain_coordinate_row(
    model,
    transform,
    row,
    *,
    device,
    panel_size: int,
    map_style: str,
    boundaries: Path,
    tile_cache: Path,
) -> ExplanationResult:
    import numpy as np
    import torch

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
        score = (raw_output[0] * predicted_vector.detach()).sum()
        model.zero_grad(set_to_none=True)
        score.backward()
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture the coordinate feature map.")
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=model_image.size, mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        hook.remove()

    actual = (row.lat, row.lon)
    error_km = haversine_km(*actual, *predicted)
    heatmap = overlay_heatmap_on_source(source, np.asarray(cam))
    rendered_map = _map_image(
        actual,
        predicted,
        size=panel_size,
        map_style=map_style,
        boundaries=boundaries,
        tile_cache=tile_cache,
    )
    panel = render_model_panel(
        source,
        heatmap,
        rendered_map,
        model_name="Deterministic coordinate",
        attribution_label="Grad-CAM | predicted vector direction",
        actual=actual,
        predicted=predicted,
        error_km=error_km,
        detail="Attribution target: raw output support along the detached predicted unit direction",
        panel_size=panel_size,
    )
    return ExplanationResult(panel, predicted, error_km, heatmap, {})


def explain_flow_row(
    model,
    transform,
    row,
    *,
    device,
    samples: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    waypoints: int,
    panel_size: int,
    map_style: str,
    boundaries: Path,
    tile_cache: Path,
) -> ExplanationResult:
    """Explain image support for the representative generated flow trajectory."""
    import numpy as np
    import torch

    if samples < 1 or steps < 1 or waypoints < 1:
        raise ValueError("samples, steps, and waypoints must be positive")
    if guidance_scale <= 0:
        raise ValueError("guidance scale must be positive for image attribution")
    with Image.open(row.local_path) as opened:
        source = opened.convert("RGB")
        model_image = letterbox(source)
    tensor = tensor_from_model_view(model_image, transform).unsqueeze(0).to(device)
    generator = torch.Generator(device=device).manual_seed(seed)
    step_size = 1.0 / steps
    trajectory = []
    velocities = []
    with torch.no_grad():
        features = model.encode_images(tensor)
        point = sample_uniform_sphere((samples,), device, torch.float32, generator)
        repeated_features = features.repeat_interleave(samples, dim=0)
        trajectory.append(point)
        for step in range(steps):
            path_time = torch.full((samples,), step / steps, device=device, dtype=torch.float32)
            velocity = guided_velocity(model, point, path_time, repeated_features, guidance_scale)
            velocities.append(velocity)
            point = sphere_expmap(point, step_size * velocity)
            trajectory.append(point)
        generated = trajectory[-1]
        medoid = spherical_medoid(generated)
        uncertainty_contours, uncertainty_metadata = _flow_uncertainty_ellipses(generated, medoid)
        representative = int(angular_distance(generated, medoid).argmin().item())
        radii = angular_distance(generated, medoid) * EARTH_RADIUS_KM
        median_radius = float(torch.quantile(radii, 0.5))
        p90_radius = float(torch.quantile(radii, 0.9))
        predicted = vector_to_lat_lon(*medoid.cpu().tolist())

    waypoint_indices = torch.linspace(
        0, steps - 1, min(waypoints, steps), device=device
    ).round().long().unique()
    states = torch.stack([trajectory[int(index)][representative] for index in waypoint_indices])
    reference_velocities = torch.stack([velocities[int(index)][representative] for index in waypoint_indices])
    reference_norms = reference_velocities.norm(dim=-1, keepdim=True)
    valid = reference_norms[:, 0] > 1e-7
    if not bool(valid.any()):
        raise RuntimeError("Representative flow trajectory has no non-zero velocity to explain.")
    reference_directions = reference_velocities / reference_norms.clamp_min(1e-7)
    path_times = waypoint_indices.float() / steps

    activations = gradients = None

    def capture_activations(_module, _inputs, output):
        nonlocal activations
        activations = output
        output.register_hook(capture_gradients)

    def capture_gradients(gradient):
        nonlocal gradients
        gradients = gradient

    hook = model.encoder.layer4.register_forward_hook(capture_activations)
    try:
        image_features = model.encode_images(tensor)
        waypoint_features = image_features.expand(len(states), -1)
        current_velocities = guided_velocity(
            model, states.detach(), path_times, waypoint_features, guidance_scale
        )
        score = (current_velocities * reference_directions.detach()).sum(dim=-1)[valid].mean()
        model.zero_grad(set_to_none=True)
        score.backward()
        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture the flow encoder feature map.")
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=model_image.size, mode="bilinear", align_corners=False
        )[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    finally:
        hook.remove()

    actual = (row.lat, row.lon)
    error_km = haversine_km(*actual, *predicted)
    heatmap = overlay_heatmap_on_source(source, np.asarray(cam))
    rendered_map = _map_image(
        actual,
        predicted,
        size=panel_size,
        map_style=map_style,
        boundaries=boundaries,
        tile_cache=tile_cache,
        uncertainty_contours=uncertainty_contours,
    )
    detail = (
        f"samples={samples} steps={steps} | median radius={median_radius:.0f} km "
        f"p90 radius={p90_radius:.0f} km | trajectory waypoints={len(waypoint_indices)}"
    )
    panel = render_model_panel(
        source,
        heatmap,
        rendered_map,
        model_name="Spherical flow medoid",
        attribution_label="Grad-CAM | support for medoid trajectory",
        actual=actual,
        predicted=predicted,
        error_km=error_km,
        detail=detail,
        panel_size=panel_size,
    )
    metadata = {
        "samples": samples,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "seed": seed,
        "representative_sample": representative,
        "waypoints": len(waypoint_indices),
        "median_sample_radius_km": median_radius,
        "p90_sample_radius_km": p90_radius,
        **uncertainty_metadata,
    }
    return ExplanationResult(panel, predicted, error_km, heatmap, metadata)


def render_paired_contact_sheet(
    pairs: list[tuple[ExplanationResult, ExplanationResult]],
    labels: list[str],
    *,
    panel_width: int = 1080,
) -> Image.Image:
    if not pairs or len(pairs) != len(labels):
        raise ValueError("paired explanations and labels must be non-empty and aligned")
    gap, margin, header, row_gap = 18, 30, 120, 24
    first_panel = pairs[0][0].panel
    panel_height = round(first_panel.height * panel_width / first_panel.width)
    canvas = Image.new(
        "RGB",
        (panel_width * 2 + gap + margin * 2, header + (panel_height + row_gap) * len(pairs) + margin),
        "#07111f",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 20), "Coordinate model Grad-CAM comparison", font=ImageFont.load_default(size=26), fill="#f8fafc")
    draw.text((margin, 66), "Deterministic", font=ImageFont.load_default(size=16), fill="#38bdf8")
    draw.text((margin + panel_width + gap, 66), "Spherical flow", font=ImageFont.load_default(size=16), fill="#fb7185")
    for index, ((coordinate, flow), label) in enumerate(zip(pairs, labels)):
        top = header + index * (panel_height + row_gap)
        draw.text((margin, top - 20), label, font=ImageFont.load_default(size=14), fill="#94a3b8")
        coordinate_panel = coordinate.panel.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        flow_panel = flow.panel.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
        canvas.paste(coordinate_panel, (margin, top))
        canvas.paste(flow_panel, (margin + panel_width + gap, top))
    return canvas
