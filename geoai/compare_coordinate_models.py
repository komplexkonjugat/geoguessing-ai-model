from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

from PIL import Image
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset

from .coordinates import EARTH_RADIUS_KM, lat_lon_to_vector
from .experiment_plots import render_holdout_plot, render_validation_plots
from .manifest import read_jsonl
from .model import coordinate_checkpoint_payload, coordinate_training_components
from .spherical import angular_distance, spherical_energy_score, spherical_medoid
from .spherical_flow import (
    SphericalFlowConfig,
    SphericalFlowModel,
    apply_condition_dropout,
    sample_flow_matching_inputs,
    sample_spherical_flow,
    spherical_flow_checkpoint_payload,
    spherical_flow_image_transforms,
)

STATE_VERSION = 1
METRIC_NAMES = ("mean", "median", "p90")


class CoordinateDataset(Dataset):
    def __init__(self, rows, transform, *, include_country: bool = False):
        self.rows = rows
        self.transform = transform
        self.include_country = include_country

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row.local_path) as image:
            image_tensor = self.transform(image.convert("RGB"))
        target = torch.tensor(lat_lon_to_vector(row.lat, row.lon), dtype=torch.float32)
        if self.include_country:
            return image_tensor, target, row.country or "unknown"
        return image_tensor, target


def summarize_errors(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty error list")
    ordered = sorted(values)
    return {
        "images": len(ordered),
        "mean_km": sum(ordered) / len(ordered),
        "median_km": ordered[len(ordered) // 2],
        "p90_km": ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))],
    }


def _linear_slope(values: list[float]) -> float:
    count = len(values)
    x_mean = (count - 1) / 2
    y_mean = sum(values) / count
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    return sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values)) / denominator


def convergence_is_stable(
    history: list[dict],
    model_name: str,
    *,
    minimum_epochs: int,
    patience: int,
    relative_improvement: float,
    window: int,
    maximum_relative_slope: float,
) -> tuple[bool, dict]:
    """Evaluate the practical convergence criterion for one model."""
    model_history = [item[model_name] for item in history if item[model_name]["trained_this_round"]]
    if not model_history:
        return False, {"reason": "not_trained"}
    epoch = model_history[-1]["epoch"]
    best_significant = math.inf
    last_significant_epoch = 0
    for item in model_history:
        value = item["validation_mean_km"]
        if not math.isfinite(best_significant) or value < best_significant * (1.0 - relative_improvement):
            best_significant = value
            last_significant_epoch = item["epoch"]
    epochs_without_improvement = epoch - last_significant_epoch
    if epoch < minimum_epochs:
        return False, {"reason": "minimum_epochs", "epochs_without_improvement": epochs_without_improvement}
    if len(model_history) < window:
        return False, {"reason": "window", "epochs_without_improvement": epochs_without_improvement}
    if epochs_without_improvement < patience:
        return False, {"reason": "patience", "epochs_without_improvement": epochs_without_improvement}

    recent = model_history[-window:]
    slopes = {}
    stable = True
    for metric in METRIC_NAMES:
        values = [item[f"validation_{metric}_km"] for item in recent]
        normalized = abs(_linear_slope(values)) / max(sum(values) / len(values), 1e-12)
        slopes[metric] = normalized
        stable = stable and normalized <= maximum_relative_slope
    return stable, {
        "reason": "stable" if stable else "slope",
        "epochs_without_improvement": epochs_without_improvement,
        "relative_slopes": slopes,
    }


def paired_bootstrap_intervals(
    coordinate_errors: list[float],
    flow_errors: list[float],
    *,
    samples: int = 2000,
    seed: int = 7,
) -> dict:
    if len(coordinate_errors) != len(flow_errors) or not coordinate_errors:
        raise ValueError("paired non-empty error lists must have equal length")
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    coordinate = torch.tensor(coordinate_errors, dtype=torch.float64)
    flow = torch.tensor(flow_errors, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    results = {
        model: {metric: [] for metric in METRIC_NAMES}
        for model in ("coordinate", "flow", "difference_flow_minus_coordinate")
    }
    count = len(coordinate_errors)
    median_index = count // 2
    p90_index = min(count - 1, int(count * 0.9))
    remaining = samples
    while remaining:
        chunk = min(100, remaining)
        indices = torch.randint(count, (chunk, count), generator=generator)
        coordinate_sample = coordinate[indices]
        flow_sample = flow[indices]
        coordinate_sorted = coordinate_sample.sort(dim=1).values
        flow_sorted = flow_sample.sort(dim=1).values
        coordinate_statistics = {
            "mean": coordinate_sample.mean(dim=1),
            "median": coordinate_sorted[:, median_index],
            "p90": coordinate_sorted[:, p90_index],
        }
        flow_statistics = {
            "mean": flow_sample.mean(dim=1),
            "median": flow_sorted[:, median_index],
            "p90": flow_sorted[:, p90_index],
        }
        for metric in METRIC_NAMES:
            results["coordinate"][metric].append(coordinate_statistics[metric])
            results["flow"][metric].append(flow_statistics[metric])
            results["difference_flow_minus_coordinate"][metric].append(
                flow_statistics[metric] - coordinate_statistics[metric]
            )
        remaining -= chunk

    intervals = {}
    for model, model_results in results.items():
        intervals[model] = {}
        for metric, chunks in model_results.items():
            values = torch.cat(chunks)
            intervals[model][metric] = [
                float(torch.quantile(values, 0.025)),
                float(torch.quantile(values, 0.975)),
            ]
    return intervals


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interleave deterministic coordinate and spherical-flow training until convergence"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--coordinate-learning-rate", type=float, default=3e-4)
    parser.add_argument("--flow-learning-rate", type=float, default=3e-4)
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-5)
    parser.add_argument("--lr-scheduler", choices=("none", "plateau"), default="none")
    parser.add_argument("--lr-reduction-factor", type=float, default=0.3)
    parser.add_argument("--lr-scheduler-patience", type=int, default=8)
    parser.add_argument("--lr-scheduler-threshold", type=float, default=0.005)
    parser.add_argument("--lr-scheduler-cooldown", type=int, default=2)
    parser.add_argument("--minimum-lr-ratio", type=float, default=0.01)
    parser.add_argument("--flow-weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--time-embedding-dim", type=int, default=64)
    parser.add_argument("--condition-drop-rate", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--validation-samples", type=int, default=64)
    parser.add_argument("--validation-steps", type=int, default=80)
    parser.add_argument("--minimum-epochs", type=int, default=30)
    parser.add_argument("--maximum-epochs", type=int, default=100)
    parser.add_argument("--convergence-patience", type=int, default=15)
    parser.add_argument("--relative-improvement", type=float, default=0.005)
    parser.add_argument("--convergence-window", type=int, default=10)
    parser.add_argument("--maximum-relative-slope", type=float, default=0.0025)
    parser.add_argument("--stable-evaluations", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    return parser


def _resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"CUDA is unavailable; using CPU instead of {requested}")
        return torch.device("cpu")
    return torch.device(requested)


def _loader(rows, transform, args, *, seed: int, evaluation: bool = False):
    options = {
        "batch_size": args.validation_batch_size if evaluation else args.batch_size,
        "num_workers": args.workers,
        "pin_memory": args.device.startswith("cuda"),
        "generator": torch.Generator().manual_seed(seed),
    }
    if args.workers:
        options.update(prefetch_factor=1, persistent_workers=False)
    return DataLoader(
        CoordinateDataset(rows, transform, include_country=evaluation),
        shuffle=not evaluation,
        **options,
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _train_coordinate_epoch(model, rows, transform, optimizer, device, args, epoch_seed):
    torch.manual_seed(epoch_seed)
    _synchronize(device)
    started = time.perf_counter()
    loader = _loader(rows, transform, args, seed=epoch_seed)
    model.train()
    loss_sum = 0.0
    count = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        predicted = functional.normalize(model(images), dim=1)
        loss = (1 - (predicted * targets).sum(dim=1)).mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("non-finite deterministic coordinate loss")
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach()) * targets.shape[0]
        count += targets.shape[0]
    _synchronize(device)
    return loss_sum / count, time.perf_counter() - started


def _train_flow_epoch(model, rows, transform, optimizer, scaler, device, args, epoch_seed):
    torch.manual_seed(epoch_seed)
    generator = torch.Generator(device=device).manual_seed(epoch_seed + 1_000_000)
    _synchronize(device)
    started = time.perf_counter()
    loader = _loader(rows, transform, args, seed=epoch_seed)
    model.train()
    loss_sum = 0.0
    count = 0
    amp_enabled = args.amp and device.type == "cuda"
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda").float()
        point, path_time, target_velocity = sample_flow_matching_inputs(targets, generator=generator)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            features = model.encode_images(images)
            features = apply_condition_dropout(features, args.condition_drop_rate, generator=generator)
            predicted = model.velocity(point, path_time, features)
            loss = ((predicted - target_velocity) ** 2).sum(dim=-1).mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"non-finite flow loss at batch {batch_index}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradients_finite = all(
            bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
            if parameter.grad is not None
        )
        if not gradients_finite:
            if not amp_enabled:
                raise RuntimeError(f"non-finite flow gradients at batch {batch_index}")
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            print(f"flow batch={batch_index} skipped_amp_overflow scale={scale:g}")
            continue
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        if not bool(torch.isfinite(gradient_norm)):
            raise RuntimeError(f"non-finite flow gradient norm at batch {batch_index}")
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.detach()) * targets.shape[0]
        count += targets.shape[0]
    _synchronize(device)
    if not count:
        raise RuntimeError("all flow batches were skipped")
    return loss_sum / count, time.perf_counter() - started


def _evaluate_both(coordinate_model, flow_model, rows, transform, device, args, seed):
    loader = _loader(rows, transform, args, seed=seed, evaluation=True)
    coordinate_model.eval()
    flow_model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    coordinate_errors = []
    flow_errors = []
    energy_scores = []
    countries = []
    with torch.no_grad():
        for images, targets, batch_countries in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = targets.to(device, non_blocking=device.type == "cuda")
            coordinate_prediction = functional.normalize(coordinate_model(images), dim=1)
            coordinate_errors.extend(
                (angular_distance(coordinate_prediction, targets) * EARTH_RADIUS_KM).cpu().tolist()
            )
            features = flow_model.encode_images(images)
            generated = sample_spherical_flow(
                flow_model,
                features,
                samples=args.validation_samples,
                steps=args.validation_steps,
                generator=generator,
            )
            medoid = spherical_medoid(generated)
            flow_errors.extend((angular_distance(medoid, targets) * EARTH_RADIUS_KM).cpu().tolist())
            energy_scores.extend(spherical_energy_score(generated, targets).cpu().tolist())
            countries.extend(batch_countries)
    coordinate_metrics = summarize_errors(coordinate_errors)
    flow_metrics = summarize_errors(flow_errors)
    flow_metrics["energy_score_km"] = sum(energy_scores) / len(energy_scores)
    return {
        "coordinate_metrics": coordinate_metrics,
        "flow_metrics": flow_metrics,
        "coordinate_errors": coordinate_errors,
        "flow_errors": flow_errors,
        "energy_scores": energy_scores,
        "countries": countries,
    }


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _atomic_json(payload: dict | list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _manifest_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _signature(args) -> dict:
    keys = (
        "manifest",
        "batch_size",
        "validation_batch_size",
        "workers",
        "seed",
        "coordinate_learning_rate",
        "flow_learning_rate",
        "encoder_learning_rate",
        "flow_weight_decay",
        "hidden_dim",
        "blocks",
        "time_embedding_dim",
        "condition_drop_rate",
        "gradient_clip",
        "validation_samples",
        "validation_steps",
        "minimum_epochs",
        "maximum_epochs",
        "convergence_patience",
        "relative_improvement",
        "convergence_window",
        "maximum_relative_slope",
        "stable_evaluations",
        "amp",
    )
    signature = {key: getattr(args, key) for key in keys}
    # Preserve version-1 fixed-LR signatures so existing baseline states remain resumable.
    if args.lr_scheduler != "none":
        signature.update(
            lr_scheduler=args.lr_scheduler,
            lr_reduction_factor=args.lr_reduction_factor,
            lr_scheduler_patience=args.lr_scheduler_patience,
            lr_scheduler_threshold=args.lr_scheduler_threshold,
            lr_scheduler_cooldown=args.lr_scheduler_cooldown,
            minimum_lr_ratio=args.minimum_lr_ratio,
        )
    return signature


def _new_lr_scheduler(optimizer, args):
    if args.lr_scheduler == "none":
        return None
    minimum_lrs = [group["lr"] * args.minimum_lr_ratio for group in optimizer.param_groups]
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_reduction_factor,
        patience=args.lr_scheduler_patience,
        threshold=args.lr_scheduler_threshold,
        threshold_mode="rel",
        cooldown=args.lr_scheduler_cooldown,
        min_lr=minimum_lrs,
    )


def _learning_rates(optimizer) -> list[float]:
    return [float(group["lr"]) for group in optimizer.param_groups]


def _new_coordinate_model(*, pretrained: bool):
    if pretrained:
        return coordinate_training_components()
    import torch.nn as nn
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    training_transform, evaluation_transform = spherical_flow_image_transforms()
    return model, training_transform, evaluation_transform


def _save_experiment_state(
    state_path,
    state,
    coordinate_model,
    flow_model,
    coordinate_optimizer,
    flow_optimizer,
    scaler,
    coordinate_scheduler=None,
    flow_scheduler=None,
):
    payload = {
        **state,
        "coordinate_state_dict": coordinate_model.state_dict(),
        "flow_state_dict": flow_model.state_dict(),
        "coordinate_optimizer": coordinate_optimizer.state_dict(),
        "flow_optimizer": flow_optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if coordinate_scheduler is not None:
        payload["coordinate_scheduler"] = coordinate_scheduler.state_dict()
        payload["flow_scheduler"] = flow_scheduler.state_dict()
    if torch.cuda.is_available():
        payload["cuda_rng_states"] = torch.cuda.get_rng_state_all()
    _atomic_torch_save(payload, state_path)


def _country_report(coordinate_errors, flow_errors, countries):
    grouped_coordinate = defaultdict(list)
    grouped_flow = defaultdict(list)
    for coordinate_error, flow_error, country in zip(coordinate_errors, flow_errors, countries):
        grouped_coordinate[country].append(coordinate_error)
        grouped_flow[country].append(flow_error)
    return {
        country: {
            "images": len(grouped_coordinate[country]),
            "coordinate": summarize_errors(grouped_coordinate[country]),
            "flow": summarize_errors(grouped_flow[country]),
        }
        for country in sorted(grouped_coordinate)
    }


def _holdout_report(evaluation, args):
    coordinate_errors = evaluation["coordinate_errors"]
    flow_errors = evaluation["flow_errors"]
    coordinate_summary = summarize_errors(coordinate_errors)
    flow_summary = summarize_errors(flow_errors)
    intervals = paired_bootstrap_intervals(
        coordinate_errors,
        flow_errors,
        samples=args.bootstrap_samples,
        seed=args.seed + 30_000,
    )
    coordinate_report = {}
    flow_report = {}
    difference_report = {}
    for metric in METRIC_NAMES:
        coordinate_report[f"{metric}_km"] = coordinate_summary[f"{metric}_km"]
        coordinate_report[f"{metric}_km_95_ci"] = intervals["coordinate"][metric]
        flow_report[f"{metric}_km"] = flow_summary[f"{metric}_km"]
        flow_report[f"{metric}_km_95_ci"] = intervals["flow"][metric]
        difference_report[f"{metric}_km"] = flow_summary[f"{metric}_km"] - coordinate_summary[f"{metric}_km"]
        difference_report[f"{metric}_km_95_ci"] = intervals["difference_flow_minus_coordinate"][metric]
    flow_report["energy_score_km"] = sum(evaluation["energy_scores"]) / len(evaluation["energy_scores"])
    return {
        "split": "test",
        "images": len(coordinate_errors),
        "coordinate": coordinate_report,
        "flow": flow_report,
        "difference_flow_minus_coordinate": difference_report,
        "per_country": _country_report(coordinate_errors, flow_errors, evaluation["countries"]),
        "sampling": {
            "samples": args.validation_samples,
            "steps": args.validation_steps,
            "guidance_scale": 1.0,
            "seed": args.seed + 20_000,
        },
        "bootstrap_samples": args.bootstrap_samples,
    }


def _validate_arguments(args) -> None:
    positive = (
        "batch_size",
        "validation_batch_size",
        "validation_samples",
        "validation_steps",
        "minimum_epochs",
        "maximum_epochs",
        "convergence_patience",
        "convergence_window",
        "stable_evaluations",
        "bootstrap_samples",
    )
    for name in positive:
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0:
        raise SystemExit("--workers cannot be negative")
    for name in (
        "coordinate_learning_rate",
        "flow_learning_rate",
        "encoder_learning_rate",
        "gradient_clip",
    ):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.flow_weight_decay < 0:
        raise SystemExit("--flow-weight-decay cannot be negative")
    if args.lr_scheduler != "none":
        if not 0 < args.lr_reduction_factor < 1:
            raise SystemExit("--lr-reduction-factor must be between 0 and 1")
        if args.lr_scheduler_patience < 0:
            raise SystemExit("--lr-scheduler-patience cannot be negative")
        if args.lr_scheduler_threshold < 0:
            raise SystemExit("--lr-scheduler-threshold cannot be negative")
        if args.lr_scheduler_cooldown < 0:
            raise SystemExit("--lr-scheduler-cooldown cannot be negative")
        if not 0 < args.minimum_lr_ratio <= 1:
            raise SystemExit("--minimum-lr-ratio must be between 0 and 1")
    if args.minimum_epochs > args.maximum_epochs:
        raise SystemExit("--minimum-epochs cannot exceed --maximum-epochs")
    if args.convergence_window > args.maximum_epochs:
        raise SystemExit("--convergence-window cannot exceed --maximum-epochs")
    if not 0 < args.relative_improvement < 1:
        raise SystemExit("--relative-improvement must be between 0 and 1")
    if args.maximum_relative_slope < 0:
        raise SystemExit("--maximum-relative-slope cannot be negative")
    if not 0 <= args.condition_drop_rate <= 1:
        raise SystemExit("--condition-drop-rate must be between 0 and 1")


def main() -> None:
    args = build_parser().parse_args()
    _validate_arguments(args)
    manifest = Path(args.manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "experiment-state.pt"
    history_path = output_dir / "history.json"
    coordinate_checkpoint = output_dir / "best-coordinate.pt"
    flow_checkpoint = output_dir / "best-spherical-flow.pt"
    if state_path.exists() and not args.resume:
        raise SystemExit(
            f"Experiment state already exists at {state_path}; use --resume or a new --output-dir"
        )
    device = _resolve_device(args.device)
    args.device = str(device)
    using_cuda = device.type == "cuda"
    if using_cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if using_cuda:
        torch.cuda.manual_seed_all(args.seed)

    rows = [row for row in read_jsonl(manifest) if row.local_path and row.split]
    train_rows = [row for row in rows if row.split == "train"]
    validation_rows = [row for row in rows if row.split == "validation"]
    test_rows = [row for row in rows if row.split == "test"]
    if not train_rows or not validation_rows or not test_rows:
        raise SystemExit("Manifest needs non-empty spatial train, validation, and test splits.")

    resume_payload = None
    if args.resume:
        if not state_path.exists():
            raise SystemExit(f"Cannot resume: state file does not exist: {state_path}")
        resume_payload = torch.load(state_path, map_location=device, weights_only=False)
        if resume_payload.get("version") != STATE_VERSION:
            raise SystemExit("Unsupported experiment state version")
        if resume_payload["signature"] != _signature(args):
            raise SystemExit("Resume arguments differ from the saved experiment configuration")
        if resume_payload["manifest_sha256"] != _manifest_digest(manifest):
            raise SystemExit("Manifest changed since the experiment state was saved")

    coordinate_model, training_transform, evaluation_transform = _new_coordinate_model(
        pretrained=resume_payload is None
    )
    flow_config = SphericalFlowConfig(
        hidden_dim=args.hidden_dim,
        blocks=args.blocks,
        time_embedding_dim=args.time_embedding_dim,
    )
    flow_model = SphericalFlowModel(flow_config, pretrained=resume_payload is None)
    coordinate_model.to(device)
    flow_model.to(device)
    coordinate_optimizer = torch.optim.AdamW(
        coordinate_model.parameters(), lr=args.coordinate_learning_rate
    )
    flow_optimizer = torch.optim.AdamW(
        [
            {"params": list(flow_model.encoder.parameters()), "lr": args.encoder_learning_rate},
            {"params": list(flow_model.flow_parameters()), "lr": args.flow_learning_rate},
        ],
        weight_decay=args.flow_weight_decay,
    )
    coordinate_scheduler = _new_lr_scheduler(coordinate_optimizer, args)
    flow_scheduler = _new_lr_scheduler(flow_optimizer, args)
    amp_enabled = args.amp and using_cuda
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled, init_scale=1024.0)

    if resume_payload:
        coordinate_model.load_state_dict(resume_payload.pop("coordinate_state_dict"))
        flow_model.load_state_dict(resume_payload.pop("flow_state_dict"))
        coordinate_optimizer.load_state_dict(resume_payload.pop("coordinate_optimizer"))
        flow_optimizer.load_state_dict(resume_payload.pop("flow_optimizer"))
        if coordinate_scheduler is not None:
            coordinate_scheduler.load_state_dict(resume_payload.pop("coordinate_scheduler"))
            flow_scheduler.load_state_dict(resume_payload.pop("flow_scheduler"))
        scaler.load_state_dict(resume_payload.pop("scaler"))
        torch.set_rng_state(resume_payload.pop("torch_rng_state").cpu())
        random.setstate(resume_payload.pop("python_rng_state"))
        if using_cuda and "cuda_rng_states" in resume_payload:
            torch.cuda.set_rng_state_all(
                [rng_state.cpu() for rng_state in resume_payload.pop("cuda_rng_states")]
            )
        state = resume_payload
        print(f"resumed experiment at round={state['round']}")
    else:
        state = {
            "version": STATE_VERSION,
            "signature": _signature(args),
            "manifest_sha256": _manifest_digest(manifest),
            "round": 0,
            "history": [],
            "coordinate": {
                "epoch": 0,
                "cumulative_training_seconds": 0.0,
                "best_validation_mean_km": math.inf,
                "stable_evaluations": 0,
                "converged": False,
                "hit_epoch_cap": False,
            },
            "flow": {
                "epoch": 0,
                "cumulative_training_seconds": 0.0,
                "best_validation_mean_km": math.inf,
                "stable_evaluations": 0,
                "converged": False,
                "hit_epoch_cap": False,
            },
            "holdout_complete": False,
        }

    if state["holdout_complete"]:
        print(f"experiment already completed; report={output_dir / 'holdout-report.json'}")
        return

    while not all(
        state[name]["converged"] or state[name]["hit_epoch_cap"]
        for name in ("coordinate", "flow")
    ):
        state["round"] += 1
        round_number = state["round"]
        active = {
            name: not state[name]["converged"] and not state[name]["hit_epoch_cap"]
            for name in ("coordinate", "flow")
        }
        results = {}
        order = ("coordinate", "flow") if round_number % 2 else ("flow", "coordinate")
        for name in order:
            if not active[name]:
                continue
            epoch_seed = args.seed + round_number
            if name == "coordinate":
                learning_rates = _learning_rates(coordinate_optimizer)
                loss, elapsed = _train_coordinate_epoch(
                    coordinate_model,
                    train_rows,
                    training_transform,
                    coordinate_optimizer,
                    device,
                    args,
                    epoch_seed,
                )
            else:
                learning_rates = _learning_rates(flow_optimizer)
                loss, elapsed = _train_flow_epoch(
                    flow_model,
                    train_rows,
                    training_transform,
                    flow_optimizer,
                    scaler,
                    device,
                    args,
                    epoch_seed,
                )
            state[name]["epoch"] += 1
            state[name]["cumulative_training_seconds"] += elapsed
            results[name] = {
                "loss": loss,
                "elapsed": elapsed,
                "learning_rates": learning_rates,
            }

        validation_started = time.perf_counter()
        evaluation = _evaluate_both(
            coordinate_model,
            flow_model,
            validation_rows,
            evaluation_transform,
            device,
            args,
            args.seed + 10_000,
        )
        validation_seconds = time.perf_counter() - validation_started
        if coordinate_scheduler is not None:
            for name, scheduler, optimizer, metric_key in (
                ("coordinate", coordinate_scheduler, coordinate_optimizer, "coordinate_metrics"),
                ("flow", flow_scheduler, flow_optimizer, "flow_metrics"),
            ):
                if not active[name]:
                    continue
                previous_rates = _learning_rates(optimizer)
                scheduler.step(evaluation[metric_key]["mean_km"])
                current_rates = _learning_rates(optimizer)
                if current_rates != previous_rates:
                    print(
                        f"{name} reduced learning rates "
                        f"from={previous_rates} to={current_rates}"
                    )
        history_entry = {"round": round_number, "validation_seconds": validation_seconds}
        for name, metric_key in (("coordinate", "coordinate_metrics"), ("flow", "flow_metrics")):
            metrics = evaluation[metric_key]
            previous = state["history"][-1][name] if state["history"] else {}
            history_entry[name] = {
                "epoch": state[name]["epoch"],
                "trained_this_round": active[name],
                "training_loss": results[name]["loss"] if active[name] else previous.get("training_loss"),
                "epoch_training_seconds": results[name]["elapsed"] if active[name] else 0.0,
                "cumulative_training_seconds": state[name]["cumulative_training_seconds"],
                "validation_mean_km": metrics["mean_km"],
                "validation_median_km": metrics["median_km"],
                "validation_p90_km": metrics["p90_km"],
            }
            if name == "flow":
                history_entry[name]["validation_energy_score_km"] = metrics["energy_score_km"]
            if coordinate_scheduler is not None:
                optimizer = coordinate_optimizer if name == "coordinate" else flow_optimizer
                history_entry[name]["learning_rates"] = (
                    results[name]["learning_rates"]
                    if active[name]
                    else previous.get("learning_rates")
                )
                history_entry[name]["next_learning_rates"] = _learning_rates(optimizer)
        state["history"].append(history_entry)

        coordinate_mean = evaluation["coordinate_metrics"]["mean_km"]
        if coordinate_mean < state["coordinate"]["best_validation_mean_km"]:
            state["coordinate"]["best_validation_mean_km"] = coordinate_mean
            _atomic_torch_save(coordinate_checkpoint_payload(coordinate_model), coordinate_checkpoint)
        flow_mean = evaluation["flow_metrics"]["mean_km"]
        if flow_mean < state["flow"]["best_validation_mean_km"]:
            state["flow"]["best_validation_mean_km"] = flow_mean
            _atomic_torch_save(
                spherical_flow_checkpoint_payload(
                    flow_model,
                    experiment_round=round_number,
                    validation_mean_km=flow_mean,
                ),
                flow_checkpoint,
            )

        for name in ("coordinate", "flow"):
            if not active[name]:
                continue
            stable, diagnostics = convergence_is_stable(
                state["history"],
                name,
                minimum_epochs=args.minimum_epochs,
                patience=args.convergence_patience,
                relative_improvement=args.relative_improvement,
                window=args.convergence_window,
                maximum_relative_slope=args.maximum_relative_slope,
            )
            state[name]["convergence_diagnostics"] = diagnostics
            state[name]["stable_evaluations"] = state[name]["stable_evaluations"] + 1 if stable else 0
            if state[name]["stable_evaluations"] >= args.stable_evaluations:
                state[name]["converged"] = True
                print(f"{name} converged at epoch={state[name]['epoch']}")
            elif state[name]["epoch"] >= args.maximum_epochs:
                state[name]["hit_epoch_cap"] = True
                print(f"{name} reached maximum epoch cap without satisfying convergence")

        _atomic_json(state["history"], history_path)
        _save_experiment_state(
            state_path,
            state,
            coordinate_model,
            flow_model,
            coordinate_optimizer,
            flow_optimizer,
            scaler,
            coordinate_scheduler,
            flow_scheduler,
        )
        render_validation_plots(state["history"], output_dir, round_number)
        print(
            f"round={round_number} "
            f"coordinate_epoch={state['coordinate']['epoch']} "
            f"coordinate_mean_km={coordinate_mean:.1f} "
            f"coordinate_train_seconds={state['coordinate']['cumulative_training_seconds']:.1f} "
            f"flow_epoch={state['flow']['epoch']} "
            f"flow_mean_km={flow_mean:.1f} "
            f"flow_train_seconds={state['flow']['cumulative_training_seconds']:.1f} "
            f"validation_seconds={validation_seconds:.1f}"
        )

    coordinate_payload = torch.load(coordinate_checkpoint, map_location=device, weights_only=False)
    coordinate_model.load_state_dict(coordinate_payload["state_dict"])
    flow_payload = torch.load(flow_checkpoint, map_location=device, weights_only=False)
    flow_model.load_state_dict(flow_payload["state_dict"])
    holdout = _evaluate_both(
        coordinate_model,
        flow_model,
        test_rows,
        evaluation_transform,
        device,
        args,
        args.seed + 20_000,
    )
    report = _holdout_report(holdout, args)
    report["convergence"] = {
        name: {
            "epoch": state[name]["epoch"],
            "converged": state[name]["converged"],
            "hit_epoch_cap": state[name]["hit_epoch_cap"],
            "cumulative_training_seconds": state[name]["cumulative_training_seconds"],
            "best_validation_mean_km": state[name]["best_validation_mean_km"],
        }
        for name in ("coordinate", "flow")
    }
    _atomic_json(report, output_dir / "holdout-report.json")
    render_holdout_plot(report, output_dir / "holdout-comparison.png")
    state["holdout_complete"] = True
    _save_experiment_state(
        state_path,
        state,
        coordinate_model,
        flow_model,
        coordinate_optimizer,
        flow_optimizer,
        scaler,
        coordinate_scheduler,
        flow_scheduler,
    )
    print(f"experiment complete; holdout report={output_dir / 'holdout-report.json'}")


if __name__ == "__main__":
    main()
