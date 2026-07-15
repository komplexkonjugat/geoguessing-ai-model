from __future__ import annotations

import argparse
import json
from pathlib import Path

from .comparative_explanations import (
    explain_coordinate_row,
    explain_flow_row,
    render_paired_contact_sheet,
    select_explanation_rows,
)
from .manifest import read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create paired deterministic and spherical-flow Grad-CAM contact sheets"
    )
    parser.add_argument("--coordinate-checkpoint", required=True)
    parser.add_argument("--flow-checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--regions", help="Comma-separated regions; selects one held-out image per region")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--waypoints", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--panel-size", type=int, default=420)
    parser.add_argument("--column-width", type=int, default=1080)
    parser.add_argument("--boundaries", default="data/countries.geojson")
    parser.add_argument("--map-style", choices=("osm", "schematic"), default="osm")
    parser.add_argument("--tile-cache", default="data/osm-tile-cache")
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.count < 1 or args.panel_size < 1 or args.column_width < 1:
        raise SystemExit("--count, --panel-size, and --column-width must be positive")

    import torch

    from .model import load_coordinate_checkpoint
    from .spherical_flow import load_spherical_flow_checkpoint

    device = torch.device(
        args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu"
    )
    coordinate_model, coordinate_transform = load_coordinate_checkpoint(
        Path(args.coordinate_checkpoint), str(device)
    )
    flow_model, flow_transform, _ = load_spherical_flow_checkpoint(Path(args.flow_checkpoint), device)
    rows = list(read_jsonl(Path(args.manifest)))
    try:
        chosen = select_explanation_rows(rows, count=args.count, seed=args.seed, regions=args.regions)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    pairs = []
    labels = []
    report = []
    for index, row in enumerate(chosen, start=1):
        coordinate = explain_coordinate_row(
            coordinate_model,
            coordinate_transform,
            row,
            device=device,
            panel_size=args.panel_size,
            map_style=args.map_style,
            boundaries=Path(args.boundaries),
            tile_cache=Path(args.tile_cache),
        )
        flow = explain_flow_row(
            flow_model,
            flow_transform,
            row,
            device=device,
            samples=args.samples,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed + index - 1,
            waypoints=args.waypoints,
            panel_size=args.panel_size,
            map_style=args.map_style,
            boundaries=Path(args.boundaries),
            tile_cache=Path(args.tile_cache),
        )
        pairs.append((coordinate, flow))
        labels.append(f"{row.region or 'unknown'} | image {row.image_id}")
        report.append(
            {
                "image_id": row.image_id,
                "region": row.region,
                "actual": {"latitude": row.lat, "longitude": row.lon},
                "coordinate": {
                    "latitude": coordinate.predicted[0],
                    "longitude": coordinate.predicted[1],
                    "error_km": coordinate.error_km,
                },
                "flow": {
                    "latitude": flow.predicted[0],
                    "longitude": flow.predicted[1],
                    "error_km": flow.error_km,
                    **flow.metadata,
                },
            }
        )
        print(
            f"image={row.image_id} coordinate_error_km={coordinate.error_km:.1f} "
            f"flow_error_km={flow.error_km:.1f}"
        )

    contact = render_paired_contact_sheet(pairs, labels, panel_width=args.column_width)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    contact.save(output, quality=92)
    report_path = output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote paired contact sheet to {output}")
    print(f"wrote paired report to {report_path}")


if __name__ == "__main__":
    main()
