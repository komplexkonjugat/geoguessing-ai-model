from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json

from PIL import Image

from .coordinates import haversine_km, vector_to_lat_lon
from .manifest import read_jsonl
from .model import letterbox, load_coordinate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate coordinate estimates on a held-out manifest split")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--country-alias",
        action="append",
        default=[],
        metavar="FROM=TO",
        help="Merge a manifest country label into another label in the per-country report; may be repeated.",
    )
    args = parser.parse_args()
    import torch
    from .explain import tensor_from_model_view

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model, transform = load_coordinate_checkpoint(Path(args.checkpoint), device)
    aliases = {}
    for value in args.country_alias:
        source, separator, target = value.partition("=")
        if not separator or not source or not target:
            raise SystemExit(f"Invalid --country-alias {value!r}; use FROM=TO.")
        aliases[source] = target
    rows = [row for row in read_jsonl(Path(args.manifest)) if row.split == args.split and row.local_path]
    if not rows:
        raise SystemExit(f"No usable {args.split} rows in manifest.")
    errors = []
    errors_by_country: dict[str, list[float]] = defaultdict(list)
    with torch.no_grad():
        for row in rows:
            with Image.open(row.local_path) as image:
                tensor = tensor_from_model_view(letterbox(image), transform).unsqueeze(0).to(device)
            vector = torch.nn.functional.normalize(model(tensor), dim=1)[0].cpu().tolist()
            predicted_lat, predicted_lon = vector_to_lat_lon(*vector)
            error_km = haversine_km(row.lat, row.lon, predicted_lat, predicted_lon)
            errors.append(error_km)
            errors_by_country[aliases.get(row.country, row.country)].append(error_km)
    errors.sort()

    def summary(values: list[float]) -> dict[str, float | int]:
        values = sorted(values)
        return {
            "images": len(values),
            "mean_km": sum(values) / len(values),
            "median_km": values[len(values) // 2],
            "p90_km": values[min(len(values) - 1, int(len(values) * 0.9))],
        }

    report = {
        "split": args.split,
        "images": len(errors),
        "mean_km": sum(errors) / len(errors),
        "median_km": errors[len(errors) // 2],
        "p90_km": errors[min(len(errors) - 1, int(len(errors) * 0.9))],
        "per_country": {country: summary(country_errors) for country, country_errors in sorted(errors_by_country.items())},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
