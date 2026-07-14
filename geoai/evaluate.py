from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .manifest import read_jsonl
from .model import load_checkpoint


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 10) -> float:
    total = len(confidences)
    if not total:
        return 0.0
    error = 0.0
    for bin_index in range(bins):
        lower, upper = bin_index / bins, (bin_index + 1) / bins
        members = [i for i, confidence in enumerate(confidences) if lower <= confidence < upper or (bin_index == bins - 1 and confidence == 1)]
        if members:
            accuracy = sum(correct[i] for i in members) / len(members)
            confidence = sum(confidences[i] for i in members) / len(members)
            error += len(members) / total * abs(accuracy - confidence)
    return error


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a held-out manifest split")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader, Dataset

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    model, transform, countries = load_checkpoint(Path(args.checkpoint), device)
    country_index = {country: index for index, country in enumerate(countries)}
    rows = [
        row for row in read_jsonl(Path(args.manifest))
        if row.split == args.split and row.local_path and row.country in country_index
    ]
    if not rows:
        raise SystemExit(f"No usable {args.split} rows in manifest.")

    class ManifestDataset(Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, index):
            row = rows[index]
            with Image.open(row.local_path) as image:
                return transform(image.convert("RGB")), country_index[row.country], row.country

    loader = DataLoader(ManifestDataset(), batch_size=args.batch_size, num_workers=2)
    top1 = top5 = total = 0
    country_total = defaultdict(int)
    country_top1 = defaultdict(int)
    confidences: list[float] = []
    correct: list[bool] = []
    with torch.no_grad():
        for images, labels, actual_countries in loader:
            probabilities = torch.softmax(model(images.to(device)), dim=1).cpu()
            guesses = probabilities.argmax(dim=1)
            top = probabilities.topk(min(5, len(countries)), dim=1).indices
            for index, actual_country in enumerate(actual_countries):
                is_correct = int(guesses[index]) == int(labels[index])
                top1 += int(is_correct)
                top5 += int(int(labels[index]) in top[index].tolist())
                total += 1
                country_total[actual_country] += 1
                country_top1[actual_country] += int(is_correct)
                confidences.append(float(probabilities[index, guesses[index]]))
                correct.append(is_correct)
    report = {
        "split": args.split,
        "images": total,
        "top1": top1 / total,
        "top5": top5 / total,
        "expected_calibration_error": expected_calibration_error(confidences, correct),
        "per_country_top1": {country: country_top1[country] / count for country, count in sorted(country_total.items())},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
