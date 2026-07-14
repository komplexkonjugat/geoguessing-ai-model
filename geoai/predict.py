from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .model import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a country from a local screenshot")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True, help="local screenshot path; no image is uploaded")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import torch

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model, transform, countries = load_checkpoint(Path(args.checkpoint), device)
    with Image.open(args.image) as image, torch.no_grad():
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    count = min(args.top_k, len(countries))
    values, indices = probabilities.topk(count)
    for probability, index in zip(values.tolist(), indices.tolist()):
        print(f"{countries[index]}\t{probability:.3%}")


if __name__ == "__main__":
    main()

