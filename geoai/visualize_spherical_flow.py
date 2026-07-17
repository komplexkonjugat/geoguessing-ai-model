from __future__ import annotations

import argparse
import base64
import binascii
from contextlib import nullcontext
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import mimetypes
from pathlib import Path
import threading
import time
from typing import Any, Callable, cast
import webbrowser

from PIL import Image

from .coordinates import EARTH_RADIUS_KM, vector_to_lat_lon


STATIC_DIRECTORY = Path(__file__).with_name("flow_visualizer")
CHECKPOINT_SUFFIXES = {".pt", ".pth"}
MAX_REQUEST_BYTES = 24 * 1024 * 1024
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_TEST_PARTICLES = 65_536
MODEL_EVALUATION_BATCH_SIZE = 2_048
MAX_DENSITY_PARTICLES = 8_192
EXACT_MEDOID_PARTICLES = 2_048
MEDOID_CANDIDATES = 1_024
SIGMA_CONTOUR_POINTS = 96
# Under a uniform S2 distribution, 3 N ||mean(X)||^2 converges to chi-square(3).
DIRECTIONAL_MEAN_CHI_SQUARED_99 = 11.344866730144373


def discover_checkpoints(root: Path) -> list[str]:
    """Return repository-relative checkpoint paths without deserializing them."""
    root = root.resolve()
    checkpoints = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES:
            checkpoints.append(path.relative_to(root).as_posix())
    return sorted(checkpoints, key=lambda value: ("flow" not in value.lower(), value.lower()))


def resolve_checkpoint(root: Path, value: str) -> Path:
    if not value or not value.strip():
        raise ValueError("Choose a checkpoint.")
    root = root.resolve()
    candidate = Path(value.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as error:
        raise ValueError(f"Checkpoint does not exist: {value}") from error
    if not resolved.is_relative_to(root):
        raise ValueError(f"Checkpoint must be inside {root}")
    if not resolved.is_file() or resolved.suffix.lower() not in CHECKPOINT_SUFFIXES:
        raise ValueError("Checkpoint must be a .pt or .pth file.")
    return resolved


def fibonacci_sphere(count: int, *, device):
    """Build deterministic, approximately equal-area points on S2."""
    import torch

    if count < 1:
        raise ValueError("sphere point count must be positive")
    indices = torch.arange(count, device=device, dtype=torch.float32)
    z = 1.0 - 2.0 * (indices + 0.5) / count
    longitude = indices * (math.pi * (3.0 - math.sqrt(5.0)))
    radius = torch.sqrt((1.0 - z.square()).clamp_min(0.0))
    return torch.stack((radius * torch.cos(longitude), radius * torch.sin(longitude), z), dim=-1)


def density_grid(latitude_count: int, longitude_count: int, *, device):
    import torch

    if latitude_count < 2 or longitude_count < 2:
        raise ValueError("density grid dimensions must both be at least two")
    latitude = torch.linspace(-math.pi / 2, math.pi / 2, latitude_count, device=device)
    longitude = torch.arange(longitude_count, device=device, dtype=torch.float32)
    longitude = -math.pi + 2.0 * math.pi * longitude / longitude_count
    latitudes, longitudes = torch.meshgrid(latitude, longitude, indexing="ij")
    cosine = torch.cos(latitudes)
    points = torch.stack(
        (
            cosine * torch.cos(longitudes),
            cosine * torch.sin(longitudes),
            torch.sin(latitudes),
        ),
        dim=-1,
    )
    return points.reshape(-1, 3)


def spherical_kde_log_density(
    states,
    grid,
    concentration: float,
    *,
    sample_batch_size: int = MODEL_EVALUATION_BATCH_SIZE,
):
    """Evaluate a normalized empirical von Mises-Fisher KDE per steradian."""
    import torch

    if concentration <= 0 or not math.isfinite(concentration):
        raise ValueError("KDE concentration must be finite and positive")
    if states.ndim != 3 or states.shape[-1] != 3 or states.shape[1] < 1:
        raise ValueError("states must have shape [stage, sample, 3]")
    if grid.ndim != 2 or grid.shape[-1] != 3:
        raise ValueError("grid must have shape [point, 3]")
    if sample_batch_size < 1:
        raise ValueError("sample batch size must be positive")

    # C(kappa) = kappa / (4 pi sinh(kappa)) is the S2 vMF normalizer.
    log_sinh = concentration - math.log(2.0) + math.log1p(-math.exp(-2.0 * concentration))
    log_normalizer = math.log(concentration) - math.log(4.0 * math.pi) - log_sinh
    values = []
    for state in states:
        log_sum = None
        for sample_batch in state.split(sample_batch_size):
            logits = concentration * (sample_batch.float() @ grid.float().T)
            batch_log_sum = torch.logsumexp(logits, dim=0)
            log_sum = batch_log_sum if log_sum is None else torch.logaddexp(log_sum, batch_log_sum)
        assert log_sum is not None
        density = log_sum - math.log(state.shape[0]) + log_normalizer
        values.append(density)
    return torch.stack(values)


def _evenly_spaced_indices(total: int, count: int, *, device):
    import torch

    if total < 1 or count < 1:
        raise ValueError("index counts must be positive")
    count = min(total, count)
    indices = torch.arange(count, device=device, dtype=torch.int64)
    return ((2 * indices + 1) * total // (2 * count)).clamp_max(total - 1)


def scalable_spherical_medoid(samples):
    """Return a generated medoid sample and index without unbounded O(N^2) memory."""
    import torch

    from .spherical import angular_distance, project_to_sphere, spherical_medoid

    if samples.ndim != 2 or samples.shape[-1] != 3 or samples.shape[0] < 1:
        raise ValueError("samples must have shape [sample, 3]")
    points = project_to_sphere(samples.float())
    sample_count = points.shape[0]
    if sample_count <= EXACT_MEDOID_PARTICLES:
        medoid = spherical_medoid(points)
        index = int(angular_distance(points, medoid).argmin().item())
        return medoid, index, False, sample_count

    candidate_indices = _evenly_spaced_indices(
        sample_count,
        MEDOID_CANDIDATES,
        device=points.device,
    )
    candidates = points[candidate_indices]
    costs = torch.zeros(candidates.shape[0], device=points.device, dtype=torch.float32)
    for reference_batch in points.split(MODEL_EVALUATION_BATCH_SIZE):
        dots = (candidates @ reference_batch.T).clamp(-1.0, 1.0)
        costs += torch.acos(dots).sum(dim=-1)
    candidate = int(costs.argmin().item())
    index = int(candidate_indices[candidate].item())
    return points[index], index, True, candidates.shape[0]


def traced_particle_indices(
    particle_count: int,
    representative: int,
    traced_particles: int,
    seed: int,
    *,
    device,
):
    """Select the medoid first, followed by a stable seeded sample of other particles."""
    import torch

    if not 1 <= traced_particles <= particle_count:
        raise ValueError("traced particles must be between 1 and the total particle count")
    if not 0 <= representative < particle_count:
        raise ValueError("representative particle index is out of range")
    if traced_particles == 1:
        return torch.tensor([representative], device=device, dtype=torch.int64)
    generator = torch.Generator(device=device).manual_seed((seed + 0x5EED5EED) % (2**63 - 1))
    candidates = torch.randperm(particle_count, device=device, generator=generator)
    candidates = candidates[candidates != representative]
    representative_index = torch.tensor([representative], device=device, dtype=torch.int64)
    return torch.cat((representative_index, candidates[: traced_particles - 1]))


def spherical_sigma_contours(states, *, contour_points: int = SIGMA_CONTOUR_POINTS):
    """Build tangent-covariance ellipses once a stage has a defined mean direction."""
    import torch

    from .spherical import project_to_sphere, sphere_expmap, sphere_logmap

    if states.ndim != 3 or states.shape[-1] != 3 or states.shape[1] < 2:
        raise ValueError("states must have shape [stage, sample, 3] with at least two samples")
    if contour_points < 8:
        raise ValueError("sigma contours require at least eight points")

    sample_count = states.shape[1]
    angles = 2.0 * math.pi * torch.arange(
        contour_points,
        device=states.device,
        dtype=torch.float32,
    ) / contour_points
    unit_circle = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
    contour_frames = []
    resultant_lengths = []

    for state in states:
        points = project_to_sphere(state.float())
        mean = points.mean(dim=0)
        resultant_length = mean.norm()
        resultant_lengths.append(float(resultant_length.cpu()))
        significance = 3.0 * sample_count * resultant_length.square()
        if float(significance.cpu()) <= DIRECTIONAL_MEAN_CHI_SQUARED_99:
            contour_frames.append([None, None, None])
            continue

        center = mean / resultant_length
        axis_index = int(center.abs().argmin().item())
        reference_axis = torch.zeros(3, device=states.device, dtype=torch.float32)
        reference_axis[axis_index] = 1.0
        first_basis = torch.linalg.cross(center, reference_axis)
        first_basis = first_basis / first_basis.norm().clamp_min(1e-8)
        second_basis = torch.linalg.cross(center, first_basis)

        center_batch = center.expand(sample_count, -1)
        tangents = sphere_logmap(center_batch, points)
        coordinates = torch.stack(
            ((tangents * first_basis).sum(dim=-1), (tangents * second_basis).sum(dim=-1)),
            dim=-1,
        )
        coordinates = coordinates - coordinates.mean(dim=0, keepdim=True)
        covariance = coordinates.T @ coordinates / (sample_count - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        eigenvalues = eigenvalues.clamp_min(0.0)
        if float(eigenvalues.min().cpu()) <= 1e-10:
            contour_frames.append([None, None, None])
            continue

        standard_deviations = torch.sqrt(eigenvalues)
        frame_contours = []
        for sigma in (1.0, 2.0, 3.0):
            # Beyond pi the spherical log map is not unique, so the ellipse is undefined.
            if float((sigma * standard_deviations.max()).cpu()) >= math.pi - 1e-3:
                frame_contours.append(None)
                continue
            principal_coordinates = sigma * unit_circle * standard_deviations
            tangent_coordinates = principal_coordinates @ eigenvectors.T
            contour_tangents = (
                tangent_coordinates[:, :1] * first_basis
                + tangent_coordinates[:, 1:] * second_basis
            )
            contour = sphere_expmap(center.expand(contour_points, -1), contour_tangents)
            frame_contours.append(contour.float().cpu().tolist())
        contour_frames.append(frame_contours)

    return contour_frames, resultant_lengths


def _forward_context(model, device):
    encoder = getattr(model, "encoder", None)
    if device.type == "cuda" and encoder is not None and encoder.__class__.__name__ == "CRADIOEncoder":
        import torch

        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _coordinate(vector) -> dict[str, float]:
    latitude, longitude = vector_to_lat_lon(*vector.detach().float().cpu().tolist())
    return {"latitude": latitude, "longitude": longitude}


def build_flow_visualization(
    model,
    image_features,
    *,
    samples: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    kde_concentration: float,
    traced_particles: int = 1,
    field_point_count: int = 240,
    density_latitude_count: int = 36,
    density_longitude_count: int = 72,
) -> dict:
    """Integrate an ensemble and evaluate density and vector-field snapshots."""
    import torch

    from .spherical import angular_distance, sample_uniform_sphere, sphere_expmap
    from .spherical_flow import guided_velocity

    if not 16 <= samples <= MAX_TEST_PARTICLES:
        raise ValueError(f"samples must be between 16 and {MAX_TEST_PARTICLES}")
    if not 1 <= steps <= 100:
        raise ValueError("steps must be between 1 and 100")
    if not 1 <= traced_particles <= samples:
        raise ValueError("traced particles must be between 1 and the total particle count")
    if not -10.0 <= guidance_scale <= 10.0 or not math.isfinite(guidance_scale):
        raise ValueError("guidance scale must be finite and between -10 and 10")
    if not 64 <= field_point_count <= 1024:
        raise ValueError("field point count must be between 64 and 1024")

    device = image_features.device
    generator = torch.Generator(device=device).manual_seed(seed)
    field_points = fibonacci_sphere(field_point_count, device=device)
    points = sample_uniform_sphere((samples,), device, torch.float32, generator)
    states = [points]
    fields = []

    with torch.inference_mode(), _forward_context(model, device):
        for stage in range(steps + 1):
            path_time_value = stage / steps
            if stage < steps:
                evaluation_points = torch.cat((points, field_points), dim=0)
            else:
                evaluation_points = field_points
            velocity_batches = []
            for point_batch in evaluation_points.split(MODEL_EVALUATION_BATCH_SIZE):
                path_time = torch.full(
                    (point_batch.shape[0],),
                    path_time_value,
                    device=device,
                    dtype=torch.float32,
                )
                features = image_features.expand(point_batch.shape[0], -1)
                velocity_batches.append(
                    guided_velocity(model, point_batch, path_time, features, guidance_scale)
                )
            velocity = torch.cat(velocity_batches)
            if not bool(torch.isfinite(velocity).all()):
                raise RuntimeError(f"Non-finite velocity at integration stage {stage}.")
            if stage < steps:
                sample_velocity = velocity[:samples]
                fields.append(velocity[samples:].float())
                points = sphere_expmap(points, sample_velocity / steps)
                states.append(points)
            else:
                fields.append(velocity.float())

    state_tensor = torch.stack(states).float()
    field_tensor = torch.stack(fields).float()
    kde_grid = density_grid(
        density_latitude_count,
        density_longitude_count,
        device=device,
    )
    density_indices = _evenly_spaced_indices(
        samples,
        MAX_DENSITY_PARTICLES,
        device=device,
    )
    log_density = spherical_kde_log_density(
        state_tensor[:, density_indices],
        kde_grid,
        kde_concentration,
    )
    generated = state_tensor[-1]
    medoid, representative, medoid_approximate, medoid_candidates = scalable_spherical_medoid(generated)
    trace_indices = traced_particle_indices(
        samples,
        representative,
        traced_particles,
        seed,
        device=device,
    )
    radii = angular_distance(generated, medoid) * EARTH_RADIUS_KM
    speeds = field_tensor.norm(dim=-1)
    sigma_contours, resultant_lengths = spherical_sigma_contours(state_tensor)

    density_flat = log_density.flatten()
    density_low = float(torch.quantile(density_flat, 0.02).cpu())
    density_high = float(torch.quantile(density_flat, 0.995).cpu())
    if density_high <= density_low:
        density_high = density_low + 1e-6
    speed_high = float(torch.quantile(speeds.flatten(), 0.95).cpu())

    traced_trajectories = state_tensor[:, trace_indices].permute(1, 0, 2).cpu()
    representative_trajectory = traced_trajectories[0]
    field_cpu = field_tensor.cpu()
    density_cpu = log_density.cpu()
    frames = []
    for stage in range(steps + 1):
        frames.append(
            {
                "stage": stage,
                "time": stage / steps,
                "log_density": density_cpu[stage].tolist(),
                "field": field_cpu[stage].tolist(),
                "sigma_contours": sigma_contours[stage],
                "directional_resultant": resultant_lengths[stage],
            }
        )

    return {
        "sampling": {
            "samples": samples,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "kde_concentration": kde_concentration,
            "density_particles": density_indices.shape[0],
            "traced_particles": trace_indices.shape[0],
        },
        "grid": {
            "density_shape": [density_latitude_count, density_longitude_count],
            "field_points": field_points.float().cpu().tolist(),
        },
        "scales": {
            "log_density": [density_low, density_high],
            "field_speed": [0.0, max(speed_high, 1e-8)],
        },
        "frames": frames,
        "traces": {
            "particle_indices": trace_indices.cpu().tolist(),
            "trajectories": traced_trajectories.tolist(),
        },
        "endpoint": {
            "medoid_xyz": medoid.float().cpu().tolist(),
            "coordinate": _coordinate(medoid),
            "median_sample_radius_km": float(torch.quantile(radii, 0.5).cpu()),
            "p90_sample_radius_km": float(torch.quantile(radii, 0.9).cpu()),
            "representative_particle": representative,
            "trajectory": representative_trajectory.tolist(),
            "medoid_approximate": medoid_approximate,
            "medoid_candidates": medoid_candidates,
        },
    }


def _integer_setting(payload: dict, key: str, default: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be an integer") from error


def _float_setting(payload: dict, key: str, default: float) -> float:
    try:
        value = float(payload.get(key, default))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a number") from error
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def decode_image(value: str) -> Image.Image:
    if not isinstance(value, str) or not value:
        raise ValueError("Upload an image first.")
    encoded = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("The uploaded image is not valid base64 data.") from error
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("The uploaded image must be smaller than 16 MB.")
    try:
        with Image.open(BytesIO(raw)) as opened:
            opened.load()
            return opened.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("The upload is not a supported image.") from error


class VisualizationApplication:
    def __init__(self, root: Path, device):
        self.root = root.resolve()
        self.device = device
        self._lock = threading.Lock()
        self._checkpoint_key = None
        self._model: Any = None
        self._transform: Callable[[Image.Image], Any] | None = None
        self._metadata: dict | None = None

    def checkpoints(self) -> dict:
        return {"root": str(self.root), "checkpoints": discover_checkpoints(self.root)}

    def _load_checkpoint(self, path: Path):
        from .spherical_flow import load_spherical_flow_checkpoint

        stat = path.stat()
        key = (path, stat.st_mtime_ns, stat.st_size)
        if key != self._checkpoint_key:
            model, transform, payload = load_spherical_flow_checkpoint(path, self.device)
            self._checkpoint_key = key
            self._model = model
            self._transform = cast(Callable[[Image.Image], Any], transform)
            self._metadata = payload
        assert self._transform is not None and self._metadata is not None
        return self._model, self._transform, self._metadata

    def visualize(self, payload: dict) -> dict:
        import torch

        checkpoint = resolve_checkpoint(self.root, str(payload.get("checkpoint", "")))
        image = decode_image(payload.get("image", ""))
        samples = _integer_setting(payload, "samples", 384)
        steps = _integer_setting(payload, "steps", 32)
        traced_particles = _integer_setting(payload, "traced_particles", 1)
        seed = _integer_setting(payload, "seed", 7)
        guidance_scale = _float_setting(payload, "guidance_scale", 1.0)
        concentration = _float_setting(payload, "kde_concentration", 40.0)
        started = time.perf_counter()

        # Model replacement and GPU inference are serialized so concurrent browser
        # requests cannot race the single-checkpoint cache or exhaust device memory.
        with self._lock:
            model, transform, metadata = self._load_checkpoint(checkpoint)
            image_tensor = transform(image).unsqueeze(0).to(self.device)
            with torch.inference_mode(), _forward_context(model, self.device):
                image_features = model.encode_images(image_tensor)
            result = build_flow_visualization(
                model,
                image_features,
                samples=samples,
                steps=steps,
                traced_particles=traced_particles,
                guidance_scale=guidance_scale,
                seed=seed,
                kde_concentration=concentration,
            )

        architecture = metadata.get("architecture", "unknown")
        checkpoint_metadata = {
            "path": checkpoint.relative_to(self.root).as_posix(),
            "architecture": architecture,
        }
        for key in ("case", "encoder", "task"):
            if key in metadata and isinstance(metadata[key], (str, int, float, bool)):
                checkpoint_metadata[key] = metadata[key]
        config = getattr(model, "config", None)
        if config is not None:
            checkpoint_metadata["model_config"] = asdict(config)
        result["checkpoint"] = checkpoint_metadata
        result["runtime"] = {
            "device": str(self.device),
            "seconds": time.perf_counter() - started,
        }
        return result


class VisualizationRequestHandler(BaseHTTPRequestHandler):
    server_version = "GeoAIFlowVisualizer/1.0"

    @property
    def application(self) -> VisualizationApplication:
        return cast(Any, self.server).application

    def _send_bytes(self, content: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, value, status: HTTPStatus = HTTPStatus.OK):
        content = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self._send_bytes(content, "application/json; charset=utf-8", status)

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route == "/api/checkpoints":
            self._send_json(self.application.checkpoints())
            return
        if route == "/api/health":
            self._send_json({"status": "ok", "device": str(self.application.device)})
            return
        static_name = "index.html" if route == "/" else route.removeprefix("/")
        if static_name not in {"index.html", "app.js", "styles.css"}:
            self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        path = STATIC_DIRECTORY / static_name
        if not path.is_file():
            self._send_json({"error": "Visualizer assets are missing."}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self._send_bytes(path.read_bytes(), content_type)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/visualize":
            self._send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValueError("Request body must be smaller than 24 MB.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            self._send_json(self.application.visualize(payload))
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except Exception as error:
            self.log_error("visualization failed: %s", error)
            self._send_json({"error": f"Visualization failed: {error}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def log_message(self, format, *args):
        print(f"[{self.log_date_time_string()}] {format % args}")


class VisualizationServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, application: VisualizationApplication):
        super().__init__(address, VisualizationRequestHandler)
        self.application = application


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the interactive spherical-flow visualizer")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root containing checkpoints")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--open-browser", action="store_true")
    return parser


def _resolve_device(requested: str):
    import torch

    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def main() -> None:
    args = build_parser().parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"--root is not a directory: {args.root}")
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    device = _resolve_device(args.device)
    application = VisualizationApplication(args.root, device)
    server = VisualizationServer((args.host, args.port), application)
    url = f"http://{args.host}:{args.port}"
    print(f"Spherical-flow visualizer: {url}")
    print(f"Checkpoint root: {application.root}")
    print(f"Inference device: {device}")
    if args.open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
