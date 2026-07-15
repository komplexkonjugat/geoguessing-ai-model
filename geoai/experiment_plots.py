from __future__ import annotations

from pathlib import Path
import shutil

from PIL import Image, ImageDraw, ImageFont

BACKGROUND = "#07111f"
PANEL = "#0e1b2d"
GRID = "#26364c"
TEXT = "#edf4ff"
MUTED = "#91a4bd"
COORDINATE_COLOR = "#38bdf8"
FLOW_COLOR = "#fb7185"
LR_CASE_STYLES = (
    ("baseline_coordinate", "Baseline deterministic", "#a78bfa"),
    ("baseline_flow", "Baseline flow", "#2dd4bf"),
    ("scheduled_coordinate", "Scheduled deterministic", "#60a5fa"),
    ("scheduled_flow", "Scheduled flow", "#4ade80"),
)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = BOLD_FONT_PATH if bold else FONT_PATH
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _atomic_save(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    image.save(temporary, format="PNG")
    temporary.replace(path)


def _draw_line_subplot(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    coordinate_points: list[tuple[float, float]],
    flow_points: list[tuple[float, float]],
    *,
    title: str,
    x_label: str,
    y_range: tuple[float, float],
) -> None:
    panel_left, panel_top, panel_right, panel_bottom = box
    draw.rounded_rectangle(box, radius=22, fill=PANEL)
    draw.text((panel_left + 30, panel_top + 24), title, font=_font(23, bold=True), fill=TEXT)
    left, top = panel_left + 92, panel_top + 78
    right, bottom = panel_right - 30, panel_bottom - 66
    all_points = coordinate_points + flow_points
    if not all_points:
        raise ValueError("at least one plot point is required")
    x_values = [point[0] for point in all_points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = y_range
    if x_min == x_max:
        x_min, x_max = x_min - 0.5, x_max + 0.5

    for index in range(5):
        fraction = index / 4
        y = bottom - fraction * (bottom - top)
        value = y_min + fraction * (y_max - y_min)
        draw.line((left, y, right, y), fill=GRID, width=2)
        draw.text((left - 14, y), f"{value:.0f}", font=_font(14), fill=MUTED, anchor="rm")
    for index in range(5):
        fraction = index / 4
        x = left + fraction * (right - left)
        value = x_min + fraction * (x_max - x_min)
        draw.text((x, bottom + 23), f"{value:.1f}", font=_font(14), fill=MUTED, anchor="mm")
    draw.text((panel_left + 28, (top + bottom) / 2), "km", font=_font(15), fill=MUTED, anchor="mm")
    draw.text(((left + right) / 2, panel_bottom - 24), x_label, font=_font(15), fill=MUTED, anchor="mm")

    def transform(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        return [
            (
                left + (x - x_min) / (x_max - x_min) * (right - left),
                bottom - (y - y_min) / (y_max - y_min) * (bottom - top),
            )
            for x, y in points
        ]

    for points, color in ((coordinate_points, COORDINATE_COLOR), (flow_points, FLOW_COLOR)):
        transformed = transform(points)
        if len(transformed) > 1:
            draw.line(transformed, fill=color, width=4, joint="curve")
        for x, y in transformed:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)


def _draw_multi_line_subplot(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    series: list[tuple[list[tuple[float, float]], str]],
    *,
    title: str,
    x_label: str,
    y_range: tuple[float, float],
) -> None:
    panel_left, panel_top, panel_right, panel_bottom = box
    draw.rounded_rectangle(box, radius=22, fill=PANEL)
    draw.text((panel_left + 30, panel_top + 24), title, font=_font(23, bold=True), fill=TEXT)
    left, top = panel_left + 92, panel_top + 78
    right, bottom = panel_right - 30, panel_bottom - 66
    all_points = [point for points, _ in series for point in points]
    x_values = [point[0] for point in all_points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = y_range
    if x_min == x_max:
        x_min, x_max = x_min - 0.5, x_max + 0.5
    for index in range(5):
        fraction = index / 4
        y = bottom - fraction * (bottom - top)
        value = y_min + fraction * (y_max - y_min)
        draw.line((left, y, right, y), fill=GRID, width=2)
        draw.text((left - 14, y), f"{value:.0f}", font=_font(14), fill=MUTED, anchor="rm")
        x = left + fraction * (right - left)
        x_value = x_min + fraction * (x_max - x_min)
        draw.text((x, bottom + 23), f"{x_value:.1f}", font=_font(14), fill=MUTED, anchor="mm")
    draw.text((panel_left + 28, (top + bottom) / 2), "km", font=_font(15), fill=MUTED, anchor="mm")
    draw.text(((left + right) / 2, panel_bottom - 24), x_label, font=_font(15), fill=MUTED, anchor="mm")
    for points, color in series:
        transformed = [
            (
                left + (x - x_min) / (x_max - x_min) * (right - left),
                bottom - (y - y_min) / (y_max - y_min) * (bottom - top),
            )
            for x, y in points
        ]
        if len(transformed) > 1:
            draw.line(transformed, fill=color, width=4, joint="curve")
        for x, y in transformed:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)


def render_validation_plots(history: list[dict], output_dir: Path, round_number: int) -> Path:
    """Render six comparisons as one 3x2 dashboard and archive the round."""
    if not history:
        raise ValueError("history cannot be empty")
    plots_dir = output_dir / "plots"
    archive_dir = plots_dir / f"round-{round_number:03d}"
    image = Image.new("RGB", (1800, 1660), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((55, 35), "Coordinate model validation", font=_font(40, bold=True), fill=TEXT)
    draw.text(
        (55, 88),
        f"Round {round_number} · six views · same spatial split · lower is better",
        font=_font(19),
        fill=MUTED,
    )
    draw.rounded_rectangle((1280, 35, 1490, 82), radius=14, fill="#13263b")
    draw.ellipse((1300, 50, 1318, 68), fill=COORDINATE_COLOR)
    draw.text((1330, 59), "Deterministic", font=_font(16), fill=TEXT, anchor="lm")
    draw.rounded_rectangle((1510, 35, 1745, 82), radius=14, fill="#13263b")
    draw.ellipse((1530, 50, 1548, 68), fill=FLOW_COLOR)
    draw.text((1560, 59), "Spherical flow", font=_font(16), fill=TEXT, anchor="lm")
    specifications = (
        ("mean", "validation_mean_km", "Mean validation error"),
        ("median", "validation_median_km", "Median validation error"),
        ("p90", "validation_p90_km", "P90 validation error"),
    )
    for row, (_slug, metric, title) in enumerate(specifications):
        coordinate_epoch = [(float(item["coordinate"]["epoch"]), item["coordinate"][metric]) for item in history]
        flow_epoch = [(float(item["flow"]["epoch"]), item["flow"][metric]) for item in history]
        all_y = [value for _, value in coordinate_epoch + flow_epoch]
        y_padding = max(10.0, (max(all_y) - min(all_y)) * 0.15)
        y_range = (max(0.0, min(all_y) - y_padding), max(all_y) + y_padding)
        top = 135 + row * 495
        _draw_line_subplot(
            draw,
            (45, top, 880, top + 460),
            coordinate_epoch,
            flow_epoch,
            title=f"{title} by epoch",
            x_label="model epoch",
            y_range=y_range,
        )
        coordinate_time = [
            (item["coordinate"]["cumulative_training_seconds"] / 60.0, item["coordinate"][metric])
            for item in history
        ]
        flow_time = [
            (item["flow"]["cumulative_training_seconds"] / 60.0, item["flow"][metric])
            for item in history
        ]
        _draw_line_subplot(
            draw,
            (920, top, 1755, top + 460),
            coordinate_time,
            flow_time,
            title=f"{title} by training time",
            x_label="training minutes",
            y_range=y_range,
        )
    latest = plots_dir / "validation-dashboard.png"
    _atomic_save(image, latest)
    archive_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest, archive_dir / latest.name)
    return latest


def render_holdout_plot(report: dict, output: Path) -> None:
    """Render final held-out metrics with bootstrap intervals and country means."""
    width, height = 1500, 1030
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((58, 42), "Final held-out comparison", font=_font(40, bold=True), fill=TEXT)
    draw.text(
        (58, 96),
        f"Untouched spatial test split · {report['images']} images · lower is better",
        font=_font(20),
        fill=MUTED,
    )

    draw.rounded_rectangle((50, 145, 1450, 530), radius=22, fill=PANEL)
    draw.text((82, 175), "OVERALL POINT-ESTIMATE ERROR", font=_font(18, bold=True), fill=MUTED)
    draw.text((510, 215), "Deterministic", font=_font(24, bold=True), fill=COORDINATE_COLOR, anchor="mm")
    draw.text((1080, 215), "Spherical flow", font=_font(24, bold=True), fill=FLOW_COLOR, anchor="mm")
    metrics = (("mean", "Mean"), ("median", "Median"), ("p90", "P90"))
    maximum = max(
        report[model][f"{metric}_km"]
        for model in ("coordinate", "flow")
        for metric, _ in metrics
    ) * 1.08
    for index, (metric, display) in enumerate(metrics):
        y = 285 + index * 72
        draw.text((82, y + 10), display, font=_font(21, bold=True), fill=TEXT, anchor="lm")
        for x, model, color in ((245, "coordinate", COORDINATE_COLOR), (815, "flow", FLOW_COLOR)):
            value = report[model][f"{metric}_km"]
            low, high = report[model][f"{metric}_km_95_ci"]
            draw.rounded_rectangle((x, y, x + 390, y + 20), radius=10, fill="#1c2b40")
            draw.rounded_rectangle((x, y, x + 390 * value / maximum, y + 20), radius=10, fill=color)
            draw.text((x + 410, y + 10), f"{value:.1f} km", font=_font(19, bold=True), fill=TEXT, anchor="lm")
            draw.text((x + 410, y + 34), f"95% CI {low:.1f}–{high:.1f}", font=_font(14), fill=MUTED, anchor="lm")

    draw.rounded_rectangle((50, 555, 1450, 930), radius=22, fill=PANEL)
    draw.text((82, 585), "MEAN ERROR BY COUNTRY", font=_font(18, bold=True), fill=MUTED)
    countries = sorted(report["per_country"])
    country_maximum = max(
        report["per_country"][country][model]["mean_km"]
        for country in countries
        for model in ("coordinate", "flow")
    ) * 1.08
    for index, country in enumerate(countries):
        y = 650 + index * 72
        draw.text((82, y + 10), country, font=_font(21, bold=True), fill=TEXT, anchor="lm")
        for x, model, color in ((210, "coordinate", COORDINATE_COLOR), (790, "flow", FLOW_COLOR)):
            value = report["per_country"][country][model]["mean_km"]
            draw.rounded_rectangle((x, y, x + 400, y + 20), radius=10, fill="#1c2b40")
            draw.rounded_rectangle((x, y, x + 400 * value / country_maximum, y + 20), radius=10, fill=color)
            draw.text((x + 420, y + 10), f"{value:.1f} km", font=_font(18, bold=True), fill=TEXT, anchor="lm")
    energy = report["flow"]["energy_score_km"]
    draw.rounded_rectangle((1030, 570, 1415, 615), radius=14, fill="#202b47")
    draw.text((1222, 592), f"Flow energy score: {energy:.1f} km", font=_font(17, bold=True), fill="#d7c8ff", anchor="mm")
    draw.text(
        (75, 975),
        "Best validation checkpoints · paired bootstrap intervals · energy score is distribution-only",
        font=_font(17),
        fill=MUTED,
    )
    _atomic_save(image, output)


def render_lr_schedule_validation_plots(history: list[dict], output_dir: Path, round_number: int) -> Path:
    """Render four-case mean, median, and p90 histories by epoch and training time."""
    if not history:
        raise ValueError("history cannot be empty")
    plots_dir = output_dir / "plots"
    archive_dir = plots_dir / f"round-{round_number:03d}"
    image = Image.new("RGB", (1800, 1660), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((55, 35), "Learning-rate schedule comparison", font=_font(40, bold=True), fill=TEXT)
    draw.text(
        (55, 88),
        f"Round {round_number} · four paired cases · lower is better",
        font=_font(19),
        fill=MUTED,
    )
    for index, (_, label, color) in enumerate(LR_CASE_STYLES):
        x = 850 + (index % 2) * 440
        y = 35 + (index // 2) * 46
        draw.rounded_rectangle((x, y, x + 410, y + 40), radius=12, fill="#13263b")
        draw.ellipse((x + 15, y + 12, x + 31, y + 28), fill=color)
        draw.text((x + 42, y + 20), label, font=_font(15), fill=TEXT, anchor="lm")

    for row_index, (metric, title) in enumerate(
        (("mean", "Mean validation error"), ("median", "Median validation error"), ("p90", "P90 validation error"))
    ):
        epoch_series = []
        time_series = []
        all_y = []
        for case, _, color in LR_CASE_STYLES:
            epochs = [(float(item[case]["epoch"]), item[case][f"validation_{metric}_km"]) for item in history]
            times = [
                (item[case]["cumulative_training_seconds"] / 60.0, item[case][f"validation_{metric}_km"])
                for item in history
            ]
            epoch_series.append((epochs, color))
            time_series.append((times, color))
            all_y.extend(value for _, value in epochs)
        padding = max(10.0, (max(all_y) - min(all_y)) * 0.15)
        y_range = (max(0.0, min(all_y) - padding), max(all_y) + padding)
        top = 135 + row_index * 495
        _draw_multi_line_subplot(
            draw,
            (45, top, 880, top + 460),
            epoch_series,
            title=f"{title} by epoch",
            x_label="case epoch",
            y_range=y_range,
        )
        _draw_multi_line_subplot(
            draw,
            (920, top, 1755, top + 460),
            time_series,
            title=f"{title} by training time",
            x_label="training minutes",
            y_range=y_range,
        )
    latest = plots_dir / "lr-schedule-validation-dashboard.png"
    _atomic_save(image, latest)
    archive_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest, archive_dir / latest.name)
    return latest


def render_lr_schedule_holdout_plot(report: dict, output: Path) -> None:
    """Render final four-case holdout point errors."""
    width, height = 1500, 820
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((58, 42), "Learning-rate schedule holdout comparison", font=_font(40, bold=True), fill=TEXT)
    draw.text(
        (58, 96),
        f"Spatial test split · {report['images']} images · lower is better",
        font=_font(20),
        fill=MUTED,
    )
    draw.rounded_rectangle((50, 145, 1450, 730), radius=22, fill=PANEL)
    metrics = (("mean_km", "Mean"), ("median_km", "Median"), ("p90_km", "P90"))
    maximum = max(report["cases"][case][metric] for case, _, _ in LR_CASE_STYLES for metric, _ in metrics) * 1.08
    for metric_index, (metric, metric_label) in enumerate(metrics):
        y = 205 + metric_index * 165
        draw.text((80, y + 20), metric_label, font=_font(22, bold=True), fill=TEXT, anchor="lm")
        for case_index, (case, label, color) in enumerate(LR_CASE_STYLES):
            bar_y = y + case_index * 31
            value = report["cases"][case][metric]
            draw.rounded_rectangle((260, bar_y, 1010, bar_y + 19), radius=9, fill="#1c2b40")
            draw.rounded_rectangle((260, bar_y, 260 + 750 * value / maximum, bar_y + 19), radius=9, fill=color)
            draw.text((1028, bar_y + 9), f"{label}: {value:.1f} km", font=_font(16), fill=TEXT, anchor="lm")
    _atomic_save(image, output)
