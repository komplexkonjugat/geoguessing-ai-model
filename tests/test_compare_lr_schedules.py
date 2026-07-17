from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from geoai.compare_lr_schedules import (
    CASES,
    _new_comparison_scheduler,
    _paired_bootstrap_report,
    _resume_initial_learning_rates,
    _resume_signature_compatible,
    _scheduler_training_seconds,
    _scheduler_report,
    _scheduled_case_requires_lr_floor,
    _should_continue_training,
    _should_train_case,
    _signature,
    _validate_tempbalance_flow_rates,
    _validate_arguments,
    build_parser,
    minimum_lr_reached,
    rotating_order,
)
from geoai.experiment_plots import render_lr_schedule_holdout_plot, render_lr_schedule_validation_plots


def test_execution_order_rotates_every_case_through_each_position():
    orders = [rotating_order(round_number) for round_number in range(1, 5)]
    assert orders[0] == CASES
    for position in range(4):
        assert {order[position] for order in orders} == set(CASES)


def test_scheduled_case_only_reaches_floor_when_all_parameter_groups_do():
    first = torch.nn.Parameter(torch.tensor(1.0))
    second = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD(
        [
            {"params": [first], "lr": 1e-7},
            {"params": [second], "lr": 4e-6},
        ]
    )
    assert not minimum_lr_reached(optimizer, [1e-5, 3e-4], 0.01)
    optimizer.param_groups[1]["lr"] = 3e-6
    assert minimum_lr_reached(optimizer, [1e-5, 3e-4], 0.01)


def test_inactive_scheduled_case_records_zero_scheduler_training_time():
    assert _scheduler_training_seconds({}, "scheduled_coordinate") == 0.0
    assert _scheduler_training_seconds(
        {"scheduled_coordinate": {"scheduler_seconds": 0.25}}, "scheduled_coordinate"
    ) == pytest.approx(0.25)


def test_converged_case_keeps_training_until_experiment_finishes():
    assert _should_train_case({"converged": True, "hit_epoch_cap": False})
    assert not _should_train_case({"converged": False, "hit_epoch_cap": True})


def test_evaluate_only_skips_training_before_all_cases_converge():
    state = {
        case: {"converged": case == "scheduled_coordinate", "hit_epoch_cap": False}
        for case in CASES
    }
    assert _should_continue_training(state, evaluate_only=False)
    assert not _should_continue_training(state, evaluate_only=True)


def test_evaluate_only_requires_resume():
    with pytest.raises(SystemExit, match="--evaluate-only requires --resume"):
        args = build_parser().parse_args(
            ["--manifest", "snapshot.jsonl", "--output-dir", "output", "--evaluate-only"]
        )
        _validate_arguments(args)


def test_resume_can_change_only_the_epoch_cap_without_discarding_progress():
    saved = {"seed": 7, "maximum_epochs": 1000}
    assert _resume_signature_compatible(
        saved, {"seed": 7, "maximum_epochs": 100}, completed_epoch=84
    )
    assert _resume_signature_compatible(
        saved, {"seed": 7, "maximum_epochs": 2000}, completed_epoch=84
    )
    assert not _resume_signature_compatible(
        saved, {"seed": 7, "maximum_epochs": 80}, completed_epoch=84
    )
    assert not _resume_signature_compatible(
        saved, {"seed": 8, "maximum_epochs": 100}, completed_epoch=84
    )


def test_resume_restores_original_learning_rates_instead_of_reconstructed_rates():
    expected = {case: [index + 1e-5] for index, case in enumerate(CASES)}
    fallback = {case: [99.0] for case in CASES}
    assert _resume_initial_learning_rates(
        {"initial_learning_rates": expected}, fallback, "tempbalance"
    ) == expected

    legacy = {
        "history": [
            {
                case: {"learning_rates": rates}
                for case, rates in expected.items()
            }
        ]
    }
    assert _resume_initial_learning_rates(legacy, fallback, "tempbalance") == expected
    assert _resume_initial_learning_rates(legacy, fallback, "warmup-cosine") == fallback


def test_four_way_signature_records_scheduler_and_cap_configuration():
    args = build_parser().parse_args(["--manifest", "snapshot.jsonl", "--output-dir", "output"])
    signature = _signature(args)
    assert signature["maximum_epochs"] == 200
    assert signature["lr_reduction_factor"] == 0.3
    assert signature["minimum_lr_ratio"] == 0.01
    assert "scheduler" not in signature


def test_warmup_cosine_schedule_reaches_peak_then_floor():
    args = build_parser().parse_args(
        [
            "--manifest",
            "snapshot.jsonl",
            "--output-dir",
            "output",
            "--scheduler",
            "warmup-cosine",
            "--warmup-epochs",
            "2",
            "--cosine-decay-epochs",
            "6",
        ]
    )
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1e-3)
    scheduler = _new_comparison_scheduler(optimizer, args)

    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(6):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])

    assert rates[0] == pytest.approx(5e-4)
    assert rates[2] == pytest.approx(1e-3)
    assert rates[-1] == pytest.approx(1e-5)
    assert _scheduler_report(args) == {
        "name": "warmup-cosine",
        "warmup_epochs": 2,
        "warmup_start_factor": 0.5,
        "cosine_decay_epochs": 6,
        "minimum_lr_ratio": 0.01,
    }


def test_warmup_cosine_signature_records_schedule_configuration():
    args = build_parser().parse_args(
        [
            "--manifest",
            "snapshot.jsonl",
            "--output-dir",
            "output",
            "--scheduler",
            "warmup-cosine",
        ]
    )
    signature = _signature(args)
    assert signature["scheduler"] == "warmup-cosine"
    assert signature["warmup_epochs"] == 5
    assert signature["cosine_decay_epochs"] == 100


def test_signature_records_only_explicit_scheduled_learning_rates():
    args = build_parser().parse_args(
        [
            "--manifest",
            "snapshot.jsonl",
            "--output-dir",
            "output",
            "--scheduled-encoder-learning-rate",
            "3e-4",
            "--scheduled-flow-learning-rate",
            "1e-3",
        ]
    )
    signature = _signature(args)
    assert "scheduled_coordinate_learning_rate" not in signature
    assert signature["scheduled_encoder_learning_rate"] == pytest.approx(3e-4)
    assert signature["scheduled_flow_learning_rate"] == pytest.approx(1e-3)


def test_tempbalance_plateau_signature_and_report():
    args = build_parser().parse_args(
        [
            "--manifest",
            "snapshot.jsonl",
            "--output-dir",
            "output",
            "--scheduler",
            "tempbalance-plateau",
            "--maximum-epochs",
            "1000",
        ]
    )
    signature = _signature(args)
    assert signature["scheduler"] == "tempbalance-plateau"
    assert signature["maximum_epochs"] == 1000
    assert signature["tempbalance_minimum_ratio"] == 0.5
    assert signature["tempbalance_maximum_ratio"] == 1.5
    assert _scheduler_report(args)["minimum_eigenvalues"] == 50


def test_fixed_tempbalance_preserves_exact_component_base_rates():
    args = build_parser().parse_args(
        [
            "--manifest",
            "snapshot.jsonl",
            "--output-dir",
            "output",
            "--scheduler",
            "tempbalance",
            "--scheduled-coordinate-learning-rate",
            "3e-4",
            "--scheduled-encoder-learning-rate",
            "1e-5",
            "--scheduled-flow-learning-rate",
            "3e-4",
        ]
    )
    signature = _signature(args)

    assert args.coordinate_learning_rate == pytest.approx(3e-4)
    assert args.encoder_learning_rate == pytest.approx(1e-5)
    assert args.flow_learning_rate == pytest.approx(3e-4)
    assert signature["scheduler"] == "tempbalance"
    assert signature["scheduled_coordinate_learning_rate"] == pytest.approx(3e-4)
    assert signature["scheduled_encoder_learning_rate"] == pytest.approx(1e-5)
    assert signature["scheduled_flow_learning_rate"] == pytest.approx(3e-4)
    assert _scheduler_report(args) == {
        "name": "tempbalance",
        "layer_minimum_ratio": 0.5,
        "layer_maximum_ratio": 1.5,
        "minimum_eigenvalues": 50,
        "global_schedule": None,
    }
    assert not _scheduled_case_requires_lr_floor(args)


def test_only_tempbalance_plateau_requires_equal_flow_component_rates():
    _validate_tempbalance_flow_rates("tempbalance", 1e-5, 3e-4)
    with pytest.raises(SystemExit, match="requires equal scheduled encoder and flow"):
        _validate_tempbalance_flow_rates("tempbalance-plateau", 1e-5, 3e-4)


def test_paired_report_is_scheduled_minus_baseline():
    args = SimpleNamespace(bootstrap_samples=100, seed=3)
    baseline = [10.0, 20.0, 30.0, 40.0] * 5
    scheduled = [value - 5.0 for value in baseline]
    report = _paired_bootstrap_report(baseline, scheduled, args)
    assert report["mean_km"] == pytest.approx(-5.0)
    assert report["mean_km_95_ci"] == pytest.approx([-5.0, -5.0])


def test_four_case_plots_are_written(tmp_path):
    history = []
    for epoch in range(1, 3):
        entry = {"round": epoch}
        for case_index, case in enumerate(CASES):
            entry[case] = {
                "epoch": epoch,
                "cumulative_training_seconds": epoch * (20 + case_index),
                "validation_mean_km": 300 - epoch * 10 + case_index,
                "validation_median_km": 200 - epoch * 8 + case_index,
                "validation_p90_km": 500 - epoch * 12 + case_index,
            }
        history.append(entry)
    dashboard = render_lr_schedule_validation_plots(history, tmp_path, 2)
    with Image.open(dashboard) as image:
        assert image.size == (1800, 1660)

    report = {
        "images": 20,
        "cases": {
            case: {"mean_km": 100.0, "median_km": 80.0, "p90_km": 190.0}
            for case in CASES
        },
    }
    holdout = tmp_path / "holdout.png"
    render_lr_schedule_holdout_plot(report, holdout)
    with Image.open(holdout) as image:
        assert image.size == (1500, 820)
