from PIL import Image

from geoai.explain import (
    overlay_heatmap,
    overlay_heatmap_on_source,
    render_explanation_panel,
    tensor_from_model_view,
)


def test_overlay_heatmap_returns_rgb_image():
    import numpy as np

    result = overlay_heatmap(Image.new("RGB", (4, 4), "white"), np.zeros((4, 4)))
    assert result.mode == "RGB"
    assert result.size == (4, 4)


def test_model_view_tensor_has_expected_shape():
    import torch

    class Transform:
        mean = [0.1, 0.2, 0.3]
        std = [1.0, 1.0, 1.0]

    tensor = tensor_from_model_view(Image.new("RGB", (224, 224), "white"), Transform())
    assert tensor.shape == torch.Size([3, 224, 224])


def test_render_explanation_panel_stacks_three_visuals_and_scores():
    image = Image.new("RGB", (16, 16), "white")
    result = render_explanation_panel(image, image, image, ["SE", "DE", "JP"], [0.7, 0.2, 0.1], "SE", "SE", 64)
    assert result.width == 64 * 3 + 36 * 2 + 20 * 2
    assert result.height > 64


def test_full_source_overlay_preserves_source_size():
    import numpy as np

    source = Image.new("RGB", (400, 200), "white")
    result = overlay_heatmap_on_source(source, np.zeros((320, 320)))
    assert result.size == source.size
