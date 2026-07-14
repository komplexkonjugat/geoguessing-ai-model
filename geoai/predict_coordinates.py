from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .coordinates import vector_to_lat_lon
from .model import letterbox, load_coordinate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate latitude/longitude from a local image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import torch
    from .explain import tensor_from_model_view

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model, transform = load_coordinate_checkpoint(Path(args.checkpoint), device)
    with Image.open(args.image) as opened, torch.no_grad():
        tensor = tensor_from_model_view(letterbox(opened), transform).unsqueeze(0).to(device)
        vector = torch.nn.functional.normalize(model(tensor), dim=1)[0].cpu().tolist()
    lat, lon = vector_to_lat_lon(*vector)
    print(f"latitude={lat:.6f}\nlongitude={lon:.6f}")


if __name__ == "__main__":
    main()
