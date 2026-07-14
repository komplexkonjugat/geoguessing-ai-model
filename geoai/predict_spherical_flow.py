from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .coordinates import EARTH_RADIUS_KM, vector_to_lat_lon


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample image-conditioned coordinates on S2")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--include-samples", action="store_true")
    return parser


def _resolve_device(requested: str, torch):
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def _coordinate(vector) -> dict[str, float]:
    latitude, longitude = vector_to_lat_lon(*vector.tolist())
    return {"latitude": latitude, "longitude": longitude}


def main() -> None:
    args = build_parser().parse_args()
    if args.samples < 1 or args.steps < 1:
        raise SystemExit("--samples and --steps must be positive")

    import torch

    from .spherical import angular_distance, spherical_medoid
    from .spherical_flow import load_spherical_flow_checkpoint, sample_spherical_flow

    device = _resolve_device(args.device, torch)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model, transform, _ = load_spherical_flow_checkpoint(Path(args.checkpoint), device)
    with Image.open(args.image) as image:
        image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with torch.no_grad():
        # The embedding is computed once and reused by every vectorized trajectory.
        image_features = model.encode_images(image_tensor)
        generated = sample_spherical_flow(
            model,
            image_features,
            samples=args.samples,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        )[0]
        medoid = spherical_medoid(generated)
        radii = angular_distance(generated, medoid) * EARTH_RADIUS_KM
        median_radius = float(torch.quantile(radii, 0.5).cpu())
        p90_radius = float(torch.quantile(radii, 0.9).cpu())

    point_estimate = _coordinate(medoid.cpu())
    result = {
        "point_estimate": point_estimate,
        "uncertainty_km": {
            "median_sample_radius": median_radius,
            "p90_sample_radius": p90_radius,
        },
        "sampling": {
            "samples": args.samples,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
        },
    }
    if args.include_samples:
        result["generated_coordinates"] = [_coordinate(vector) for vector in generated.cpu()]

    if args.format == "json":
        print(json.dumps(result, indent=2))
    else:
        print(f"latitude={point_estimate['latitude']:.6f}")
        print(f"longitude={point_estimate['longitude']:.6f}")
        print(f"samples={args.samples}")
        print(f"median_sample_radius_km={median_radius:.1f}")
        print(f"p90_sample_radius_km={p90_radius:.1f}")


if __name__ == "__main__":
    main()
