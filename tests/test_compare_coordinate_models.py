from pathlib import Path

from PIL import Image

from geoai.compare_coordinate_models import (
    convergence_is_stable,
    paired_bootstrap_intervals,
    summarize_errors,
)
from geoai.experiment_plots import render_holdout_plot, render_validation_plots


def test_summarize_errors_uses_deployable_error_statistics():
    summary = summarize_errors([1.0, 2.0, 3.0, 4.0, 100.0])
    assert summary == {"images": 5, "mean_km": 22.0, "median_km": 3.0, "p90_km": 100.0}


def test_convergence_requires_patience_and_flat_metrics():
    history = []
    for epoch in range(1, 31):
        value = 100.0 if epoch >= 11 else 120.0 - 2.0 * epoch
        model = {
            "epoch": epoch,
            "trained_this_round": True,
            "validation_mean_km": value,
            "validation_median_km": value * 0.8,
            "validation_p90_km": value * 1.6,
        }
        history.append({"coordinate": model, "flow": model})
    stable, diagnostics = convergence_is_stable(
        history,
        "coordinate",
        minimum_epochs=20,
        patience=10,
        relative_improvement=0.005,
        window=8,
        maximum_relative_slope=0.0025,
    )
    assert stable
    assert diagnostics["reason"] == "stable"


def test_paired_bootstrap_intervals_preserve_clear_model_difference():
    coordinate = [10.0, 11.0, 12.0, 13.0, 14.0] * 10
    flow = [value + 5.0 for value in coordinate]
    intervals = paired_bootstrap_intervals(coordinate, flow, samples=200, seed=3)
    low, high = intervals["difference_flow_minus_coordinate"]["mean"]
    assert abs(low - 5.0) < 1e-12
    assert abs(high - 5.0) < 1e-12


def test_validation_and_holdout_plots_are_written(tmp_path: Path):
    history = []
    for epoch in range(1, 4):
        history.append(
            {
                "round": epoch,
                "coordinate": {
                    "epoch": epoch,
                    "cumulative_training_seconds": epoch * 20.0,
                    "validation_mean_km": 300.0 - epoch * 10,
                    "validation_median_km": 220.0 - epoch * 8,
                    "validation_p90_km": 500.0 - epoch * 12,
                },
                "flow": {
                    "epoch": epoch,
                    "cumulative_training_seconds": epoch * 25.0,
                    "validation_mean_km": 330.0 - epoch * 15,
                    "validation_median_km": 230.0 - epoch * 9,
                    "validation_p90_km": 520.0 - epoch * 14,
                },
            }
        )
    dashboard = render_validation_plots(history, tmp_path, 3)
    assert dashboard.name == "validation-dashboard.png"
    with Image.open(dashboard) as image:
        assert image.size == (1800, 1660)
    archived = list((tmp_path / "plots" / "round-003").glob("*.png"))
    assert [path.name for path in archived] == ["validation-dashboard.png"]

    report = {
        "images": 20,
        "coordinate": {
            "mean_km": 100.0,
            "mean_km_95_ci": [90.0, 110.0],
            "median_km": 80.0,
            "median_km_95_ci": [70.0, 90.0],
            "p90_km": 190.0,
            "p90_km_95_ci": [170.0, 210.0],
        },
        "flow": {
            "mean_km": 95.0,
            "mean_km_95_ci": [85.0, 105.0],
            "median_km": 75.0,
            "median_km_95_ci": [65.0, 85.0],
            "p90_km": 180.0,
            "p90_km_95_ci": [160.0, 200.0],
            "energy_score_km": 70.0,
        },
        "per_country": {
            "SE": {
                "coordinate": {"mean_km": 100.0},
                "flow": {"mean_km": 95.0},
            }
        },
    }
    holdout_path = tmp_path / "holdout.png"
    render_holdout_plot(report, holdout_path)
    with Image.open(holdout_path) as image:
        assert image.size == (1500, 1030)
