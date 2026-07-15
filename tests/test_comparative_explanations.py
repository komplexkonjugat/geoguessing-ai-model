from pathlib import Path

from PIL import Image
import torch

from geoai.comparative_explanations import (
    ExplanationResult,
    explain_flow_row,
    render_paired_contact_sheet,
    select_explanation_rows,
)
from geoai.manifest import ImageRecord
from geoai.spherical_flow import SphericalFlowConfig, SphericalFlowModel, spherical_flow_image_transforms


def test_row_selection_uses_same_held_out_regions_for_both_models(tmp_path: Path):
    rows = [
        ImageRecord("a", "mapillary", "", 59.0, 18.0, region="stockholm", split="test", local_path="a.jpg"),
        ImageRecord("b", "mapillary", "", 57.0, 12.0, region="gothenburg", split="test", local_path="b.jpg"),
        ImageRecord("c", "mapillary", "", 55.0, 13.0, region="malmo", split="train", local_path="c.jpg"),
    ]
    selected = select_explanation_rows(rows, count=2, seed=3, regions="stockholm,gothenburg")
    assert [row.image_id for row in selected] == ["a", "b"]


def test_paired_contact_sheet_places_models_side_by_side():
    panel = Image.new("RGB", (300, 120), "white")
    result = ExplanationResult(panel, (0.0, 0.0), 0.0, panel, {})
    sheet = render_paired_contact_sheet([(result, result), (result, result)], ["first", "second"], panel_width=150)
    assert sheet.width == 150 * 2 + 18 + 30 * 2
    assert sheet.height > 120


def test_flow_gradcam_runs_without_pretrained_download(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (96, 64), "white").save(image_path)
    row = ImageRecord(
        "id",
        "mapillary",
        "",
        59.0,
        18.0,
        country="SE",
        region="stockholm",
        split="test",
        local_path=str(image_path),
    )
    model = SphericalFlowModel(
        SphericalFlowConfig(hidden_dim=16, blocks=1, time_embedding_dim=8), pretrained=False
    ).eval()
    torch.nn.init.normal_(model.final.weight, std=0.05)
    _, transform = spherical_flow_image_transforms()
    result = explain_flow_row(
        model,
        transform,
        row,
        device=torch.device("cpu"),
        samples=2,
        steps=2,
        guidance_scale=1.0,
        seed=5,
        waypoints=2,
        panel_size=64,
        map_style="schematic",
        boundaries=tmp_path / "missing.geojson",
        tile_cache=tmp_path / "tiles",
    )
    assert result.panel.width == 64 * 3 + 30 * 2 + 18 * 2
    assert result.heatmap.size == (96, 64)
    assert result.metadata["samples"] == 2
    assert result.metadata["uncertainty_semimajor_km"] >= result.metadata["uncertainty_semiminor_km"] >= 0
    assert torch.isfinite(torch.tensor(result.error_km))
