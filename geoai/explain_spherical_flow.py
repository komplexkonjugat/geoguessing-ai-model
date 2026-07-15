from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .comparative_explanations import explain_flow_row, select_explanation_rows
from .manifest import read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualise spherical-flow medoid predictions with trajectory-support Grad-CAM"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--regions", help="Comma-separated regions; selects one held-out image per region")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--waypoints", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--panel-size", type=int, default=480)
    parser.add_argument("--boundaries", default="data/countries.geojson")
    parser.add_argument("--map-style", choices=("osm", "schematic"), default="osm")
    parser.add_argument("--tile-cache", default="data/osm-tile-cache")
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.count < 1 or args.panel_size < 1:
        raise SystemExit("--count and --panel-size must be positive")

    import torch

    from .spherical_flow import load_spherical_flow_checkpoint

    device = torch.device(
        args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu"
    )
    model, transform, _ = load_spherical_flow_checkpoint(Path(args.checkpoint), device)
    rows = list(read_jsonl(Path(args.manifest)))
    try:
        chosen = select_explanation_rows(rows, count=args.count, seed=args.seed, regions=args.regions)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    panels = []
    for index, row in enumerate(chosen, start=1):
        result = explain_flow_row(
            model,
            transform,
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
        path = output_dir / f"spherical-flow-example-{index:02d}-{row.image_id}.jpg"
        result.panel.save(path, quality=94)
        panels.append(result.panel)
        print(
            f"{path.name}: actual={row.lat:.4f},{row.lon:.4f} "
            f"predicted={result.predicted[0]:.4f},{result.predicted[1]:.4f} "
            f"error_km={result.error_km:.1f}"
        )

    contact = Image.new("RGB", (panels[0].width, panels[0].height * len(panels)), "#0b1220")
    for index, panel in enumerate(panels):
        contact.paste(panel, (0, index * panel.height))
    contact_path = output_dir / "spherical-flow-examples-contact-sheet.jpg"
    contact.save(contact_path, quality=92)
    print(f"wrote contact sheet to {contact_path}")


if __name__ == "__main__":
    main()
