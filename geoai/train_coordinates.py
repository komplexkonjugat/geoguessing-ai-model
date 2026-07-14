from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .coordinates import lat_lon_to_vector
from .manifest import read_jsonl
from .model import coordinate_checkpoint_payload, coordinate_training_components


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a coordinate-regression model from a curated manifest")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4, help="CPU workers for image loading (default: 4)")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as functional
    from torch.utils.data import DataLoader, Dataset

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    using_cuda = device != "cpu"
    if using_cuda:
        torch.backends.cudnn.benchmark = True
    rows = [row for row in read_jsonl(Path(args.manifest)) if row.local_path and row.split]
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    if not train_rows or not validation_rows:
        raise SystemExit("Manifest needs non-empty spatial train and validation splits.")
    model, training_transform, evaluation_transform = coordinate_training_components()

    class CoordinateDataset(Dataset):
        def __init__(self, items, transform):
            self.items, self.transform = items, transform
        def __len__(self): return len(self.items)
        def __getitem__(self, index):
            row = self.items[index]
            with Image.open(row.local_path) as image:
                tensor = self.transform(image.convert("RGB"))
            return tensor, torch.tensor(lat_lon_to_vector(row.lat, row.lon), dtype=torch.float32)

    loader_options = {
        "num_workers": args.workers,
        "pin_memory": using_cuda,
    }
    if args.workers:
        # Avoid keeping several 128-image batches in RAM while still loading in parallel.
        loader_options.update(prefetch_factor=1, persistent_workers=True)
    train_loader = DataLoader(
        CoordinateDataset(train_rows, training_transform), batch_size=args.batch_size, shuffle=True, **loader_options
    )
    validation_loader = DataLoader(
        CoordinateDataset(validation_rows, evaluation_transform), batch_size=args.batch_size, **loader_options
    )
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_km = float("inf")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for images, targets in train_loader:
            optimizer.zero_grad()
            predicted = functional.normalize(model(images.to(device, non_blocking=using_cuda)), dim=1)
            loss = (1 - (predicted * targets.to(device, non_blocking=using_cuda)).sum(dim=1)).mean()
            loss.backward()
            optimizer.step()
        model.eval()
        errors = []
        with torch.no_grad():
            for images, targets in validation_loader:
                predicted = functional.normalize(model(images.to(device, non_blocking=using_cuda)), dim=1).cpu()
                dots = (predicted * targets).sum(dim=1).clamp(-1, 1)
                errors.extend((torch.acos(dots) * 6371.0088).tolist())
        mean_km = sum(errors) / len(errors)
        print(f"epoch={epoch + 1} validation_mean_km={mean_km:.1f}")
        if mean_km < best_km:
            best_km = mean_km
            torch.save(coordinate_checkpoint_payload(model), output)
    print(f"saved best coordinate checkpoint ({best_km:.1f} km validation mean) to {output}")


if __name__ == "__main__":
    main()
