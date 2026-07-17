from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import random
import time

import torch

from .compare_coordinate_models import (
    METRIC_NAMES,
    _atomic_json,
    _atomic_torch_save,
    _evaluate_both,
    _learning_rates,
    _manifest_digest,
    _new_coordinate_model,
    _new_lr_scheduler,
    _resolve_device,
    _train_coordinate_epoch,
    _train_flow_epoch,
    convergence_is_stable,
    paired_bootstrap_intervals,
    summarize_errors,
)
from .manifest import read_jsonl
from .model import coordinate_checkpoint_payload
from .experiment_plots import render_lr_schedule_holdout_plot, render_lr_schedule_validation_plots
from .spherical_flow import (
    SphericalFlowConfig,
    SphericalFlowModel,
    spherical_flow_checkpoint_payload,
)
from .tempbalance import FixedTempBalance, TempBalance, TempBalancePlateau

STATE_VERSION = 1
CASES = (
    "baseline_coordinate",
    "baseline_flow",
    "scheduled_coordinate",
    "scheduled_flow",
)
SCHEDULED_CASES = ("scheduled_coordinate", "scheduled_flow")
TEMPBALANCE_SCHEDULERS = ("tempbalance", "tempbalance-plateau")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interleave fixed-LR and scheduled coordinate models"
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
    parser.add_argument("--scheduled-coordinate-learning-rate", type=float)
    parser.add_argument("--scheduled-flow-learning-rate", type=float)
    parser.add_argument("--scheduled-encoder-learning-rate", type=float)
    parser.add_argument("--lr-reduction-factor", type=float, default=0.3)
    parser.add_argument("--lr-scheduler-patience", type=int, default=8)
    parser.add_argument("--lr-scheduler-threshold", type=float, default=0.005)
    parser.add_argument("--lr-scheduler-cooldown", type=int, default=2)
    parser.add_argument("--minimum-lr-ratio", type=float, default=0.01)
    parser.add_argument(
        "--scheduler",
        choices=("plateau", "warmup-cosine", "tempbalance", "tempbalance-plateau"),
        default="plateau",
    )
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--warmup-start-factor", type=float, default=0.5)
    parser.add_argument("--cosine-decay-epochs", type=int, default=100)
    parser.add_argument("--tempbalance-minimum-ratio", type=float, default=0.5)
    parser.add_argument("--tempbalance-maximum-ratio", type=float, default=1.5)
    parser.add_argument("--tempbalance-minimum-eigenvalues", type=int, default=50)
    parser.add_argument("--flow-weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--time-embedding-dim", type=int, default=64)
    parser.add_argument("--condition-drop-rate", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--validation-samples", type=int, default=64)
    parser.add_argument("--validation-steps", type=int, default=80)
    parser.add_argument("--minimum-epochs", type=int, default=30)
    parser.add_argument("--maximum-epochs", type=int, default=200)
    parser.add_argument("--convergence-patience", type=int, default=15)
    parser.add_argument("--relative-improvement", type=float, default=0.005)
    parser.add_argument("--convergence-window", type=int, default=10)
    parser.add_argument("--maximum-relative-slope", type=float, default=0.0025)
    parser.add_argument("--stable-evaluations", type=int, default=3)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    return parser


def _validate_arguments(args) -> None:
    if args.evaluate_only and not args.resume:
        raise SystemExit("--evaluate-only requires --resume")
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
    for name in (
        "scheduled_coordinate_learning_rate",
        "scheduled_flow_learning_rate",
        "scheduled_encoder_learning_rate",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.flow_weight_decay < 0:
        raise SystemExit("--flow-weight-decay cannot be negative")
    if not 0 < args.lr_reduction_factor < 1:
        raise SystemExit("--lr-reduction-factor must be between 0 and 1")
    if args.lr_scheduler_patience < 0 or args.lr_scheduler_cooldown < 0:
        raise SystemExit("scheduler patience and cooldown cannot be negative")
    if args.lr_scheduler_threshold < 0:
        raise SystemExit("--lr-scheduler-threshold cannot be negative")
    if not 0 < args.minimum_lr_ratio <= 1:
        raise SystemExit("--minimum-lr-ratio must be between 0 and 1")
    if args.warmup_epochs < 1:
        raise SystemExit("--warmup-epochs must be positive")
    if not 0 < args.warmup_start_factor <= 1:
        raise SystemExit("--warmup-start-factor must be between 0 and 1")
    if args.cosine_decay_epochs <= args.warmup_epochs:
        raise SystemExit("--cosine-decay-epochs must exceed --warmup-epochs")
    if args.cosine_decay_epochs > args.maximum_epochs:
        raise SystemExit("--cosine-decay-epochs cannot exceed --maximum-epochs")
    if not 0 < args.tempbalance_minimum_ratio <= args.tempbalance_maximum_ratio:
        raise SystemExit("TempBalance ratios must be positive and ordered")
    if args.tempbalance_minimum_eigenvalues < 2:
        raise SystemExit("--tempbalance-minimum-eigenvalues must be at least 2")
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
        "lr_reduction_factor",
        "lr_scheduler_patience",
        "lr_scheduler_threshold",
        "lr_scheduler_cooldown",
        "minimum_lr_ratio",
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
    if args.scheduler != "plateau":
        signature.update(
            scheduler=args.scheduler,
        )
        if args.scheduler == "warmup-cosine":
            signature.update(
                warmup_epochs=args.warmup_epochs,
                warmup_start_factor=args.warmup_start_factor,
                cosine_decay_epochs=args.cosine_decay_epochs,
            )
        else:
            signature.update(
                tempbalance_minimum_ratio=args.tempbalance_minimum_ratio,
                tempbalance_maximum_ratio=args.tempbalance_maximum_ratio,
                tempbalance_minimum_eigenvalues=args.tempbalance_minimum_eigenvalues,
            )
    signature.update(
        {
            key: getattr(args, key)
            for key in (
                "scheduled_coordinate_learning_rate",
                "scheduled_flow_learning_rate",
                "scheduled_encoder_learning_rate",
            )
            if getattr(args, key) is not None
        }
    )
    return signature


def _resume_signature_compatible(saved: dict, current: dict, completed_epoch: int) -> bool:
    if saved == current:
        return True
    saved = dict(saved)
    current = dict(current)
    saved_maximum_epochs = saved.pop("maximum_epochs", None)
    maximum_epochs = current.pop("maximum_epochs", None)
    return (
        saved == current
        and saved_maximum_epochs is not None
        and maximum_epochs is not None
        and maximum_epochs >= completed_epoch
    )


def _resume_initial_learning_rates(
    state: dict, fallback: dict[str, list[float]], scheduler: str
) -> dict:
    if "initial_learning_rates" in state:
        return {
            case: [float(rate) for rate in rates]
            for case, rates in state["initial_learning_rates"].items()
        }
    if scheduler != "warmup-cosine" and state.get("history"):
        first = state["history"][0]
        if all(first.get(case, {}).get("learning_rates") for case in CASES):
            return {
                case: [float(rate) for rate in first[case]["learning_rates"]]
                for case in CASES
            }
    return fallback


def rotating_order(round_number: int) -> tuple[str, ...]:
    offset = (round_number - 1) % len(CASES)
    return CASES[offset:] + CASES[:offset]


def minimum_lr_reached(optimizer, initial_rates, ratio: float) -> bool:
    return all(
        current <= initial * ratio * (1.0 + 1e-9)
        for current, initial in zip(_learning_rates(optimizer), initial_rates)
    )


def _scheduler_training_seconds(results: dict, case: str) -> float:
    return results.get(case, {}).get("scheduler_seconds", 0.0)


def _should_train_case(case_state: dict) -> bool:
    return not case_state["hit_epoch_cap"]


def _should_continue_training(state: dict, evaluate_only: bool) -> bool:
    return not evaluate_only and not all(
        state[case]["converged"] or state[case]["hit_epoch_cap"] for case in CASES
    )


def _scheduled_case_requires_lr_floor(args) -> bool:
    return args.scheduler != "tempbalance"


def _validate_tempbalance_flow_rates(
    scheduler: str, encoder_learning_rate: float, flow_learning_rate: float
) -> None:
    if scheduler == "tempbalance-plateau" and encoder_learning_rate != flow_learning_rate:
        raise SystemExit(
            "TempBalance plateau scheduling requires equal scheduled encoder and flow base rates"
        )


def _new_comparison_scheduler(optimizer, args, *, controller=None, base_learning_rate=None):
    if args.scheduler == "plateau":
        args.lr_scheduler = "plateau"
        return _new_lr_scheduler(optimizer, args)
    if args.scheduler == "tempbalance":
        if controller is None:
            raise ValueError("TempBalance scheduling requires a controller")
        return FixedTempBalance(optimizer, controller)
    if args.scheduler == "tempbalance-plateau":
        if controller is None or base_learning_rate is None:
            raise ValueError("TempBalance scheduling requires a controller and base learning rate")
        return TempBalancePlateau(
            optimizer,
            controller,
            base_learning_rate=base_learning_rate,
            factor=args.lr_reduction_factor,
            patience=args.lr_scheduler_patience,
            threshold=args.lr_scheduler_threshold,
            cooldown=args.lr_scheduler_cooldown,
            minimum_ratio=args.minimum_lr_ratio,
        )

    decay_epochs = args.cosine_decay_epochs - args.warmup_epochs

    def multiplier(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            progress = epoch / args.warmup_epochs
            return args.warmup_start_factor + (1.0 - args.warmup_start_factor) * progress
        progress = min((epoch - args.warmup_epochs) / decay_epochs, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.minimum_lr_ratio + (1.0 - args.minimum_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _scheduler_report(args) -> dict:
    if args.scheduler == "plateau":
        return {
            "name": "plateau",
            "factor": args.lr_reduction_factor,
            "patience": args.lr_scheduler_patience,
            "threshold": args.lr_scheduler_threshold,
            "cooldown": args.lr_scheduler_cooldown,
            "minimum_lr_ratio": args.minimum_lr_ratio,
        }
    if args.scheduler == "warmup-cosine":
        return {
            "name": "warmup-cosine",
            "warmup_epochs": args.warmup_epochs,
            "warmup_start_factor": args.warmup_start_factor,
            "cosine_decay_epochs": args.cosine_decay_epochs,
            "minimum_lr_ratio": args.minimum_lr_ratio,
        }
    if args.scheduler == "tempbalance":
        return {
            "name": "tempbalance",
            "layer_minimum_ratio": args.tempbalance_minimum_ratio,
            "layer_maximum_ratio": args.tempbalance_maximum_ratio,
            "minimum_eigenvalues": args.tempbalance_minimum_eigenvalues,
            "global_schedule": None,
        }
    return {
        "name": "tempbalance-plateau",
        "factor": args.lr_reduction_factor,
        "patience": args.lr_scheduler_patience,
        "threshold": args.lr_scheduler_threshold,
        "cooldown": args.lr_scheduler_cooldown,
        "minimum_lr_ratio": args.minimum_lr_ratio,
        "layer_minimum_ratio": args.tempbalance_minimum_ratio,
        "layer_maximum_ratio": args.tempbalance_maximum_ratio,
        "minimum_eigenvalues": args.tempbalance_minimum_eigenvalues,
    }


def _case_metrics(evaluation: dict) -> dict:
    return {
        "baseline_coordinate": {
            "metrics": evaluation["baseline"]["coordinate_metrics"],
            "errors": evaluation["baseline"]["coordinate_errors"],
        },
        "baseline_flow": {
            "metrics": evaluation["baseline"]["flow_metrics"],
            "errors": evaluation["baseline"]["flow_errors"],
            "energy_scores": evaluation["baseline"]["energy_scores"],
        },
        "scheduled_coordinate": {
            "metrics": evaluation["scheduled"]["coordinate_metrics"],
            "errors": evaluation["scheduled"]["coordinate_errors"],
        },
        "scheduled_flow": {
            "metrics": evaluation["scheduled"]["flow_metrics"],
            "errors": evaluation["scheduled"]["flow_errors"],
            "energy_scores": evaluation["scheduled"]["energy_scores"],
        },
    }


def _evaluate_cases(models, rows, transform, device, args, seed) -> dict:
    return _case_metrics(
        {
            "baseline": _evaluate_both(
                models["baseline_coordinate"],
                models["baseline_flow"],
                rows,
                transform,
                device,
                args,
                seed,
            ),
            "scheduled": _evaluate_both(
                models["scheduled_coordinate"],
                models["scheduled_flow"],
                rows,
                transform,
                device,
                args,
                seed,
            ),
        }
    )


def _save_state(path, state, models, optimizers, scalers, schedulers) -> None:
    payload = {
        **state,
        "model_state_dicts": {name: model.state_dict() for name, model in models.items()},
        "optimizer_state_dicts": {
            name: optimizer.state_dict() for name, optimizer in optimizers.items()
        },
        "scaler_state_dicts": {name: scaler.state_dict() for name, scaler in scalers.items()},
        "scheduler_state_dicts": {
            name: scheduler.state_dict() for name, scheduler in schedulers.items()
        },
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_states"] = torch.cuda.get_rng_state_all()
    _atomic_torch_save(payload, path)


def _paired_bootstrap_report(baseline_errors, scheduled_errors, args) -> dict:
    baseline = summarize_errors(baseline_errors)
    scheduled = summarize_errors(scheduled_errors)
    intervals = paired_bootstrap_intervals(
        baseline_errors,
        scheduled_errors,
        samples=args.bootstrap_samples,
        seed=args.seed + 30_000,
    )
    result = {}
    for metric in METRIC_NAMES:
        result[f"{metric}_km"] = scheduled[f"{metric}_km"] - baseline[f"{metric}_km"]
        result[f"{metric}_km_95_ci"] = intervals["difference_flow_minus_coordinate"][metric]
    return result


def _country_report(cases, countries) -> dict:
    result = {}
    for country in sorted(set(countries)):
        indices = [index for index, value in enumerate(countries) if value == country]
        result[country] = {
            "images": len(indices),
            **{
                case: summarize_errors([cases[case]["errors"][index] for index in indices])
                for case in CASES
            },
        }
    return result


def _holdout_report(evaluation, countries, state, optimizers, initial_rates, args) -> dict:
    report = {
        "split": "test",
        "images": len(evaluation["baseline_coordinate"]["errors"]),
        "cases": {},
        "scheduled_minus_baseline": {
            "coordinate": _paired_bootstrap_report(
                evaluation["baseline_coordinate"]["errors"],
                evaluation["scheduled_coordinate"]["errors"],
                args,
            ),
            "flow": _paired_bootstrap_report(
                evaluation["baseline_flow"]["errors"],
                evaluation["scheduled_flow"]["errors"],
                args,
            ),
        },
        "per_country": _country_report(evaluation, countries),
        "sampling": {
            "samples": args.validation_samples,
            "steps": args.validation_steps,
            "guidance_scale": 1.0,
            "seed": args.seed + 20_000,
        },
        "bootstrap_samples": args.bootstrap_samples,
        "scheduler": _scheduler_report(args),
    }
    for case in CASES:
        summary = summarize_errors(evaluation[case]["errors"])
        if case.endswith("flow"):
            summary["energy_score_km"] = sum(evaluation[case]["energy_scores"]) / len(
                evaluation[case]["energy_scores"]
            )
        summary.update(
            epoch=state[case]["epoch"],
            converged=state[case]["converged"],
            hit_epoch_cap=state[case]["hit_epoch_cap"],
            cumulative_training_seconds=state[case]["cumulative_training_seconds"],
            best_validation_mean_km=state[case]["best_validation_mean_km"],
            final_learning_rates=_learning_rates(optimizers[case]),
            initial_learning_rates=initial_rates[case],
        )
        report["cases"][case] = summary
    return report


def main() -> None:
    args = build_parser().parse_args()
    _validate_arguments(args)
    manifest = Path(args.manifest).resolve()
    args.manifest = str(manifest)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "experiment-state.pt"
    history_path = output_dir / "history.json"
    checkpoints = {case: output_dir / f"best-{case.replace('_', '-')}.pt" for case in CASES}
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
        signature = _signature(args)
        completed_epoch = max(resume_payload[case]["epoch"] for case in CASES)
        if not _resume_signature_compatible(
            resume_payload["signature"], signature, completed_epoch
        ):
            raise SystemExit("Resume arguments differ from the saved experiment configuration")
        resume_payload["signature"] = signature
        if resume_payload["manifest_sha256"] != _manifest_digest(manifest):
            raise SystemExit("Manifest changed since the experiment state was saved")

    baseline_coordinate, training_transform, evaluation_transform = _new_coordinate_model(
        pretrained=resume_payload is None
    )
    scheduled_coordinate = copy.deepcopy(baseline_coordinate)
    flow_config = SphericalFlowConfig(
        hidden_dim=args.hidden_dim,
        blocks=args.blocks,
        time_embedding_dim=args.time_embedding_dim,
    )
    baseline_flow = SphericalFlowModel(flow_config, pretrained=resume_payload is None)
    scheduled_flow = copy.deepcopy(baseline_flow)
    models = {
        "baseline_coordinate": baseline_coordinate,
        "baseline_flow": baseline_flow,
        "scheduled_coordinate": scheduled_coordinate,
        "scheduled_flow": scheduled_flow,
    }
    for model in models.values():
        model.to(device)

    scheduled_coordinate_learning_rate = (
        args.scheduled_coordinate_learning_rate or args.coordinate_learning_rate
    )
    scheduled_encoder_learning_rate = (
        args.scheduled_encoder_learning_rate or args.encoder_learning_rate
    )
    scheduled_flow_learning_rate = (
        args.scheduled_flow_learning_rate or args.flow_learning_rate
    )
    tempbalance_controllers = {}
    tempbalance_setup_seconds = {}
    if args.scheduler in TEMPBALANCE_SCHEDULERS:
        _validate_tempbalance_flow_rates(
            args.scheduler,
            scheduled_encoder_learning_rate,
            scheduled_flow_learning_rate,
        )
        tempbalance_controllers = {
            "scheduled_coordinate": TempBalance(
                scheduled_coordinate,
                minimum_ratio=args.tempbalance_minimum_ratio,
                maximum_ratio=args.tempbalance_maximum_ratio,
                minimum_eigenvalues=args.tempbalance_minimum_eigenvalues,
            ),
            "scheduled_flow": TempBalance(
                scheduled_flow,
                minimum_ratio=args.tempbalance_minimum_ratio,
                maximum_ratio=args.tempbalance_maximum_ratio,
                minimum_eigenvalues=args.tempbalance_minimum_eigenvalues,
            ),
        }
        setup_started = time.perf_counter()
        scheduled_coordinate_parameters = tempbalance_controllers[
            "scheduled_coordinate"
        ].optimizer_groups(scheduled_coordinate_learning_rate)
        tempbalance_setup_seconds["scheduled_coordinate"] = (
            time.perf_counter() - setup_started
        )
        scheduled_flow_base_rates = (
            scheduled_flow_learning_rate
            if args.scheduler == "tempbalance-plateau"
            else {"encoder": scheduled_encoder_learning_rate, "": scheduled_flow_learning_rate}
        )
        setup_started = time.perf_counter()
        scheduled_flow_parameters = tempbalance_controllers[
            "scheduled_flow"
        ].optimizer_groups(scheduled_flow_base_rates)
        tempbalance_setup_seconds["scheduled_flow"] = time.perf_counter() - setup_started
    else:
        scheduled_coordinate_parameters = scheduled_coordinate.parameters()
        scheduled_flow_parameters = [
            {
                "params": list(scheduled_flow.encoder.parameters()),
                "lr": scheduled_encoder_learning_rate,
            },
            {
                "params": list(scheduled_flow.flow_parameters()),
                "lr": scheduled_flow_learning_rate,
            },
        ]
    optimizers = {
        "baseline_coordinate": torch.optim.AdamW(
            baseline_coordinate.parameters(), lr=args.coordinate_learning_rate
        ),
        "scheduled_coordinate": torch.optim.AdamW(
            scheduled_coordinate_parameters, lr=scheduled_coordinate_learning_rate
        ),
        "baseline_flow": torch.optim.AdamW(
            [
                {"params": list(baseline_flow.encoder.parameters()), "lr": args.encoder_learning_rate},
                {"params": list(baseline_flow.flow_parameters()), "lr": args.flow_learning_rate},
            ],
            weight_decay=args.flow_weight_decay,
        ),
        "scheduled_flow": torch.optim.AdamW(
            scheduled_flow_parameters,
            weight_decay=args.flow_weight_decay,
        ),
    }
    initial_rates = {case: _learning_rates(optimizer) for case, optimizer in optimizers.items()}
    scheduled_base_rates = {
        "scheduled_coordinate": scheduled_coordinate_learning_rate,
        "scheduled_flow": scheduled_flow_learning_rate,
    }
    schedulers = {
        case: _new_comparison_scheduler(
            optimizers[case],
            args,
            controller=tempbalance_controllers.get(case),
            base_learning_rate=scheduled_base_rates[case],
        )
        for case in SCHEDULED_CASES
    }
    amp_enabled = args.amp and using_cuda
    scalers = {
        case: torch.amp.GradScaler("cuda", enabled=amp_enabled, init_scale=1024.0)
        for case in ("baseline_flow", "scheduled_flow")
    }

    if resume_payload:
        initial_rates = _resume_initial_learning_rates(
            resume_payload, initial_rates, args.scheduler
        )
        model_states = resume_payload.pop("model_state_dicts")
        optimizer_states = resume_payload.pop("optimizer_state_dicts")
        scaler_states = resume_payload.pop("scaler_state_dicts")
        scheduler_states = resume_payload.pop("scheduler_state_dicts")
        for case in CASES:
            models[case].load_state_dict(model_states[case])
            optimizers[case].load_state_dict(optimizer_states[case])
        for case, scaler in scalers.items():
            scaler.load_state_dict(scaler_states[case])
        for case, scheduler in schedulers.items():
            scheduler.load_state_dict(scheduler_states[case])
        torch.set_rng_state(resume_payload.pop("torch_rng_state").cpu())
        random.setstate(resume_payload.pop("python_rng_state"))
        if using_cuda and "cuda_rng_states" in resume_payload:
            torch.cuda.set_rng_state_all(
                [rng_state.cpu() for rng_state in resume_payload.pop("cuda_rng_states")]
            )
        state = resume_payload
        state["initial_learning_rates"] = initial_rates
        print(f"resumed experiment at round={state['round']}")
    else:
        state = {
            "version": STATE_VERSION,
            "signature": _signature(args),
            "manifest_sha256": _manifest_digest(manifest),
            "initial_learning_rates": initial_rates,
            "round": 0,
            "history": [],
            **{
                case: {
                    "epoch": 0,
                    "setup_training_seconds": tempbalance_setup_seconds.get(case, 0.0),
                    "cumulative_training_seconds": tempbalance_setup_seconds.get(case, 0.0),
                    "best_validation_mean_km": math.inf,
                    "stable_evaluations": 0,
                    "converged": False,
                    "hit_epoch_cap": False,
                }
                for case in CASES
            },
            "holdout_complete": False,
        }

    if state["holdout_complete"]:
        print(f"experiment already completed; report={output_dir / 'holdout-report.json'}")
        return

    while _should_continue_training(state, args.evaluate_only):
        state["round"] += 1
        round_number = state["round"]
        active = {case: _should_train_case(state[case]) for case in CASES}
        results = {}
        for case in rotating_order(round_number):
            if not active[case]:
                continue
            epoch_seed = args.seed + round_number
            rates = _learning_rates(optimizers[case])
            if case.endswith("coordinate"):
                loss, elapsed = _train_coordinate_epoch(
                    models[case],
                    train_rows,
                    training_transform,
                    optimizers[case],
                    device,
                    args,
                    epoch_seed,
                )
            else:
                loss, elapsed = _train_flow_epoch(
                    models[case],
                    train_rows,
                    training_transform,
                    optimizers[case],
                    scalers[case],
                    device,
                    args,
                    epoch_seed,
                )
            state[case]["epoch"] += 1
            state[case]["cumulative_training_seconds"] += elapsed
            results[case] = {"loss": loss, "elapsed": elapsed, "learning_rates": rates}

        validation_started = time.perf_counter()
        evaluation = _evaluate_cases(
            models,
            validation_rows,
            evaluation_transform,
            device,
            args,
            args.seed + 10_000,
        )
        validation_seconds = time.perf_counter() - validation_started

        for case, scheduler in schedulers.items():
            if not active[case]:
                continue
            previous_rates = _learning_rates(optimizers[case])
            scheduler_started = time.perf_counter()
            if args.scheduler in ("plateau", "tempbalance-plateau"):
                scheduler.step(evaluation[case]["metrics"]["mean_km"])
            else:
                scheduler.step()
            scheduler_seconds = time.perf_counter() - scheduler_started
            if args.scheduler in TEMPBALANCE_SCHEDULERS:
                results[case]["elapsed"] += scheduler_seconds
                results[case]["scheduler_seconds"] = scheduler_seconds
                state[case]["cumulative_training_seconds"] += scheduler_seconds
            current_rates = _learning_rates(optimizers[case])
            if current_rates != previous_rates:
                if args.scheduler in TEMPBALANCE_SCHEDULERS:
                    diagnostics = scheduler.last_diagnostics
                    base_rates = diagnostics["base_learning_rates"]
                    print(
                        f"{case} TempBalance base_lr_range="
                        f"[{min(base_rates):.8g}, {max(base_rates):.8g}] "
                        f"layer_lr_range=[{min(current_rates):.8g}, {max(current_rates):.8g}]"
                    )
                else:
                    print(f"{case} updated learning rates from={previous_rates} to={current_rates}")

        entry = {"round": round_number, "validation_seconds": validation_seconds}
        for case in CASES:
            metrics = evaluation[case]["metrics"]
            previous = state["history"][-1][case] if state["history"] else {}
            entry[case] = {
                "epoch": state[case]["epoch"],
                "trained_this_round": active[case],
                "training_loss": results[case]["loss"] if active[case] else previous.get("training_loss"),
                "epoch_training_seconds": results[case]["elapsed"] if active[case] else 0.0,
                "cumulative_training_seconds": state[case]["cumulative_training_seconds"],
                "validation_mean_km": metrics["mean_km"],
                "validation_median_km": metrics["median_km"],
                "validation_p90_km": metrics["p90_km"],
                "learning_rates": (
                    results[case]["learning_rates"]
                    if active[case]
                    else previous.get("learning_rates")
                ),
                "next_learning_rates": _learning_rates(optimizers[case]),
            }
            if case in schedulers and args.scheduler in TEMPBALANCE_SCHEDULERS:
                entry[case]["tempbalance"] = schedulers[case].last_diagnostics
                entry[case]["scheduler_training_seconds"] = _scheduler_training_seconds(
                    results, case
                )
            if case.endswith("flow"):
                entry[case]["validation_energy_score_km"] = metrics["energy_score_km"]
        state["history"].append(entry)

        for case in CASES:
            mean_km = evaluation[case]["metrics"]["mean_km"]
            if mean_km < state[case]["best_validation_mean_km"]:
                state[case]["best_validation_mean_km"] = mean_km
                if case.endswith("coordinate"):
                    payload = coordinate_checkpoint_payload(models[case])
                else:
                    payload = spherical_flow_checkpoint_payload(
                        models[case],
                        experiment_round=round_number,
                        validation_mean_km=mean_km,
                    )
                _atomic_torch_save(payload, checkpoints[case])

            if not active[case]:
                continue
            stable, diagnostics = convergence_is_stable(
                state["history"],
                case,
                minimum_epochs=args.minimum_epochs,
                patience=args.convergence_patience,
                relative_improvement=args.relative_improvement,
                window=args.convergence_window,
                maximum_relative_slope=args.maximum_relative_slope,
            )
            if case in SCHEDULED_CASES:
                if _scheduled_case_requires_lr_floor(args):
                    if args.scheduler == "tempbalance-plateau":
                        at_floor = schedulers[case].minimum_lr_reached()
                    else:
                        at_floor = minimum_lr_reached(
                            optimizers[case], initial_rates[case], args.minimum_lr_ratio
                        )
                    diagnostics["minimum_learning_rate_reached"] = at_floor
                    if stable and not at_floor:
                        stable = False
                        diagnostics["reason"] = "minimum_learning_rate"
            state[case]["convergence_diagnostics"] = diagnostics
            state[case]["stable_evaluations"] = state[case]["stable_evaluations"] + 1 if stable else 0
            if (
                not state[case]["converged"]
                and state[case]["stable_evaluations"] >= args.stable_evaluations
            ):
                state[case]["converged"] = True
                print(f"{case} converged at epoch={state[case]['epoch']}")
            elif state[case]["epoch"] >= args.maximum_epochs:
                state[case]["hit_epoch_cap"] = True
                print(f"{case} reached maximum epoch cap without satisfying convergence")

        _atomic_json(state["history"], history_path)
        _save_state(state_path, state, models, optimizers, scalers, schedulers)
        render_lr_schedule_validation_plots(state["history"], output_dir, round_number)
        progress = " ".join(
            f"{case}=e{state[case]['epoch']}/{evaluation[case]['metrics']['mean_km']:.1f}km"
            for case in CASES
        )
        print(f"round={round_number} {progress} validation_seconds={validation_seconds:.1f}")

    for case in CASES:
        payload = torch.load(checkpoints[case], map_location=device, weights_only=False)
        models[case].load_state_dict(payload["state_dict"])
    holdout_raw = {
        "baseline": _evaluate_both(
            models["baseline_coordinate"],
            models["baseline_flow"],
            test_rows,
            evaluation_transform,
            device,
            args,
            args.seed + 20_000,
        ),
        "scheduled": _evaluate_both(
            models["scheduled_coordinate"],
            models["scheduled_flow"],
            test_rows,
            evaluation_transform,
            device,
            args,
            args.seed + 20_000,
        ),
    }
    holdout = _case_metrics(holdout_raw)
    report = _holdout_report(
        holdout,
        holdout_raw["baseline"]["countries"],
        state,
        optimizers,
        initial_rates,
        args,
    )
    _atomic_json(report, output_dir / "holdout-report.json")
    render_lr_schedule_holdout_plot(report, output_dir / "holdout-comparison.png")
    state["holdout_complete"] = True
    _save_state(state_path, state, models, optimizers, scalers, schedulers)
    print(f"experiment complete; holdout report={output_dir / 'holdout-report.json'}")


if __name__ == "__main__":
    main()
