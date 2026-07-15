from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image

from .coordinates import EARTH_RADIUS_KM, lat_lon_to_vector
from .manifest import read_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train conditional Riemannian flow matching on S2")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="flow-head learning rate")
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--time-embedding-dim", type=int, default=64)
    parser.add_argument("--condition-drop-rate", type=float, default=0.1)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--validation-samples", type=int, default=16)
    parser.add_argument("--validation-steps", type=int, default=80)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    return parser


def _resolve_device(requested: str, torch):
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is unavailable; using CPU instead of {requested}")
        return torch.device("cpu")
    return torch.device(requested)


def _generator(torch, device, seed: int):
    return torch.Generator(device=device).manual_seed(seed)


def _validate(model, loader, device, samples: int, steps: int, seed: int):
    import torch

    from .spherical import angular_distance, spherical_energy_score, spherical_medoid
    from .spherical_flow import sample_spherical_flow

    model.eval()
    generator = _generator(torch, device, seed)
    errors = []
    energy_scores = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda").float()
            image_features = model.encode_images(images)
            generated = sample_spherical_flow(
                model, image_features, samples=samples, steps=steps, generator=generator
            )
            medoid = spherical_medoid(generated)
            errors.extend((angular_distance(medoid, targets) * EARTH_RADIUS_KM).cpu().tolist())
            energy_scores.extend(spherical_energy_score(generated, targets).cpu().tolist())
    return sum(errors) / len(errors), sum(energy_scores) / len(energy_scores)


def main() -> None:
    args = build_parser().parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset

    from .spherical_flow import (
        SphericalFlowConfig,
        SphericalFlowModel,
        apply_condition_dropout,
        sample_flow_matching_inputs,
        spherical_flow_image_transforms,
        spherical_flow_checkpoint_payload,
    )

    if args.epochs < 1 or args.batch_size < 1 or args.validation_samples < 1 or args.validation_steps < 1:
        raise SystemExit("epochs, batch size, validation samples, and validation steps must be positive")
    if args.gradient_clip <= 0:
        raise SystemExit("--gradient-clip must be positive")
    if not 0.0 <= args.condition_drop_rate <= 1.0:
        raise SystemExit("--condition-drop-rate must be between 0 and 1")

    device = _resolve_device(args.device, torch)
    using_cuda = device.type == "cuda"
    amp_enabled = args.amp and using_cuda
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if using_cuda:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    rows = [row for row in read_jsonl(Path(args.manifest)) if row.local_path and row.split]
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    if not train_rows or not validation_rows:
        raise SystemExit("Manifest needs non-empty spatial train and validation splits.")

    training_transform, evaluation_transform = spherical_flow_image_transforms()

    class SphericalCoordinateDataset(Dataset):
        def __init__(self, items, transform):
            self.items = items
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            row = self.items[index]
            with Image.open(row.local_path) as image:
                image_tensor = self.transform(image.convert("RGB"))
            target = torch.tensor(lat_lon_to_vector(row.lat, row.lon), dtype=torch.float32)
            return image_tensor, target

    loader_options = {"num_workers": args.workers, "pin_memory": using_cuda}
    if args.workers:
        loader_options.update(prefetch_factor=1, persistent_workers=True)
    train_loader = DataLoader(
        SphericalCoordinateDataset(train_rows, training_transform),
        batch_size=args.batch_size,
        shuffle=True,
        **loader_options,
    )
    validation_loader = DataLoader(
        SphericalCoordinateDataset(validation_rows, evaluation_transform),
        batch_size=args.batch_size,
        **loader_options,
    )

    config = SphericalFlowConfig(
        hidden_dim=args.hidden_dim,
        blocks=args.blocks,
        time_embedding_dim=args.time_embedding_dim,
    )
    model = SphericalFlowModel(config, pretrained=True).to(device)
    if args.freeze_encoder:
        model.encoder.requires_grad_(False)
    parameter_groups = [
        {"params": list(model.flow_parameters()), "lr": args.learning_rate},
    ]
    if not args.freeze_encoder:
        parameter_groups.insert(
            0, {"params": list(model.encoder.parameters()), "lr": args.encoder_learning_rate}
        )
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=args.weight_decay)
    # The default 65536 scale can overflow the initially zero flow head on the
    # first fp16 backward pass even when the unscaled loss is finite.
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled, init_scale=1024.0)
    training_generator = _generator(torch, device, args.seed + 1)

    best_km = float("inf")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        if args.freeze_encoder:
            model.encoder.eval()
        loss_sum = 0.0
        example_count = 0
        for batch_index, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=using_cuda)
            targets = targets.to(device, non_blocking=using_cuda).float()
            # Sampling and all acos/sin/cos path operations stay outside autocast.
            point, path_time, target_velocity = sample_flow_matching_inputs(
                targets, generator=training_generator
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                image_features = model.encode_images(images)
                dropped_features = apply_condition_dropout(
                    image_features, args.condition_drop_rate, generator=training_generator
                )
                predicted_velocity = model.velocity(point, path_time, dropped_features)
                loss = ((predicted_velocity - target_velocity) ** 2).sum(dim=-1).mean()
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(
                    "non-finite flow loss "
                    f"at epoch={epoch + 1} batch={batch_index + 1}; "
                    f"points_finite={bool(torch.isfinite(point).all())} "
                    f"targets_finite={bool(torch.isfinite(target_velocity).all())}"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradients_finite = all(
                bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
                if parameter.grad is not None
            )
            if not gradients_finite:
                if not amp_enabled:
                    raise RuntimeError(
                        f"non-finite gradients at epoch={epoch + 1} batch={batch_index + 1}"
                    )
                scale = scaler.get_scale()
                # GradScaler recorded the overflow during unscale_ and will
                # skip this optimizer step while reducing its scale.
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                print(
                    f"epoch={epoch + 1} batch={batch_index + 1} "
                    f"skipped_amp_overflow scale={scale:g}"
                )
                continue
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            if not bool(torch.isfinite(gradient_norm)):
                raise RuntimeError(
                    f"non-finite gradient norm at epoch={epoch + 1} batch={batch_index + 1}"
                )
            scaler.step(optimizer)
            scaler.update()
            batch_size = targets.shape[0]
            loss_sum += float(loss.detach()) * batch_size
            example_count += batch_size

        if not example_count:
            raise RuntimeError("all training batches were skipped because of non-finite AMP gradients")
        validation_mean_km, validation_energy_km = _validate(
            model,
            validation_loader,
            device,
            args.validation_samples,
            args.validation_steps,
            args.seed + 10_000,
        )
        training_loss = loss_sum / example_count
        print(
            f"epoch={epoch + 1} training_flow_loss={training_loss:.6f} "
            f"validation_medoid_mean_km={validation_mean_km:.1f} "
            f"validation_energy_score_km={validation_energy_km:.1f}"
        )
        if validation_mean_km < best_km:
            best_km = validation_mean_km
            torch.save(
                spherical_flow_checkpoint_payload(
                    model,
                    training_config={
                        "condition_drop_rate": args.condition_drop_rate,
                        "encoder_learning_rate": args.encoder_learning_rate,
                        "flow_learning_rate": args.learning_rate,
                        "freeze_encoder": args.freeze_encoder,
                        "weight_decay": args.weight_decay,
                    },
                    validation={
                        "medoid_mean_km": validation_mean_km,
                        "samples": args.validation_samples,
                        "steps": args.validation_steps,
                        "seed": args.seed + 10_000,
                    },
                ),
                output,
            )
    print(f"saved best spherical-flow checkpoint ({best_km:.1f} km validation mean) to {output}")


if __name__ == "__main__":
    main()
