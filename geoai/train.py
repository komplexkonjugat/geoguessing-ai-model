from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .manifest import read_jsonl
from .model import checkpoint_payload, training_components


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a country classifier from a curated manifest")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset

    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    rows = [row for row in read_jsonl(Path(args.manifest)) if row.local_path and row.country]
    countries = sorted({row.country for row in rows})
    if len(countries) < 2:
        raise SystemExit("Need at least two country classes after curation.")
    country_index = {country: index for index, country in enumerate(countries)}
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    if not train_rows or not validation_rows:
        raise SystemExit("Manifest needs non-empty spatial train and validation splits.")
    model, training_transform, evaluation_transform = training_components(len(countries))

    class ManifestDataset(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform
        def __len__(self): return len(self.items)
        def __getitem__(self, index):
            row = self.items[index]
            with Image.open(row.local_path) as image:
                return self.transform(image.convert("RGB")), country_index[row.country]

    train_loader = DataLoader(ManifestDataset(train_rows, training_transform), batch_size=args.batch_size, shuffle=True, num_workers=2)
    validation_loader = DataLoader(ManifestDataset(validation_rows, evaluation_transform), batch_size=args.batch_size, num_workers=2)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    best_accuracy = -1.0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in validation_loader:
                predicted = model(images.to(device)).argmax(dim=1).cpu()
                correct += int((predicted == labels).sum())
                total += len(labels)
        accuracy = correct / total
        print(f"epoch={epoch + 1} validation_top1={accuracy:.3f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(checkpoint_payload(model, countries), output)
    print(f"saved best checkpoint ({best_accuracy:.3f}) to {output}")


if __name__ == "__main__":
    main()
