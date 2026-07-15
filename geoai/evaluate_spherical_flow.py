from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from PIL import Image

from .coordinates import EARTH_RADIUS_KM, lat_lon_to_vector
from .manifest import read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate spherical-flow samples on a spatial manifest split")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--country-alias",
        action="append",
        default=[],
        metavar="FROM=TO",
        help="Merge a manifest country label into another label in the per-country report; may be repeated.",
    )
    return parser


def _summary(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "images": len(ordered),
        "medoid_mean_error_km": sum(ordered) / len(ordered),
        "medoid_median_error_km": ordered[len(ordered) // 2],
        "medoid_p90_error_km": ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))],
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.samples < 1 or args.steps < 1 or args.batch_size < 1:
        raise SystemExit("--samples, --steps, and --batch-size must be positive")

    import torch
    from torch.utils.data import DataLoader, Dataset

    from .spherical import angular_distance, spherical_energy_score, spherical_medoid
    from .spherical_flow import load_spherical_flow_checkpoint, sample_spherical_flow

    device = torch.device(
        args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu"
    )
    aliases = {}
    for value in args.country_alias:
        source, separator, target = value.partition("=")
        if not separator or not source or not target:
            raise SystemExit(f"Invalid --country-alias {value!r}; use FROM=TO.")
        aliases[source] = target
    rows = [row for row in read_jsonl(Path(args.manifest)) if row.split == args.split and row.local_path]
    if not rows:
        raise SystemExit(f"No usable {args.split} rows in manifest.")
    model, transform, _ = load_spherical_flow_checkpoint(Path(args.checkpoint), device)

    class EvaluationDataset(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, index):
            row = rows[index]
            with Image.open(row.local_path) as image:
                image_tensor = transform(image.convert("RGB"))
            target = torch.tensor(lat_lon_to_vector(row.lat, row.lon), dtype=torch.float32)
            country = row.country or "unknown"
            return image_tensor, target, aliases.get(country, country)

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    if args.workers:
        loader_options.update(prefetch_factor=1, persistent_workers=True)
    loader = DataLoader(EvaluationDataset(), **loader_options)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    errors = []
    energy_scores = []
    errors_by_country: dict[str, list[float]] = defaultdict(list)
    with torch.no_grad():
        for images, targets, countries in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            image_features = model.encode_images(images)
            generated = sample_spherical_flow(
                model,
                image_features,
                samples=args.samples,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                generator=generator,
            )
            medoids = spherical_medoid(generated)
            batch_errors = (angular_distance(medoids, targets) * EARTH_RADIUS_KM).cpu().tolist()
            batch_energy = spherical_energy_score(generated, targets).cpu().tolist()
            errors.extend(batch_errors)
            energy_scores.extend(batch_energy)
            for country, error in zip(countries, batch_errors):
                errors_by_country[country].append(error)

    overall = _summary(errors)
    report = {
        "split": args.split,
        **overall,
        "mean_spherical_energy_score_km": sum(energy_scores) / len(energy_scores),
        "per_country": {
            country: _summary(country_errors)
            for country, country_errors in sorted(errors_by_country.items())
        },
        "sampling": {
            "samples": args.samples,
            "steps": args.steps,
            "guidance_scale": args.guidance_scale,
            "seed": args.seed,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
