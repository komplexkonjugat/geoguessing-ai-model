from PIL import Image

from geoai.model import MODEL_IMAGE_SIZE, letterbox, letterbox_content_box


def test_letterbox_preserves_complete_landscape_source():
    source = Image.new("RGB", (400, 200), "white")
    image = letterbox(source)
    assert image.size == (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)
    assert letterbox_content_box(source) == (0, 80, 320, 240)
