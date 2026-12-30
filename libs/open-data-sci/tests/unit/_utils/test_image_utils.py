"""Unit tests for opendatasci._utils.image_utils."""

import base64
import io
import os
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from PIL import Image

from opendatasci._utils.image_utils import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_EDGE,
    image_block,
    without_images,
)


def _decode(block: dict[str, Any]) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(block["base64"])))


def _save(image: Image.Image, path: Path, **options: Any) -> Path:
    image.save(path, **options)
    return path


def test_a_small_image_keeps_its_size(tmp_path: Path) -> None:
    block = image_block(_save(Image.new("RGB", (40, 20), "red"), tmp_path / "a.png"))
    assert (block["type"], block["mime_type"]) == ("image", "image/png")
    image = _decode(block)
    assert image.size == (40, 20)
    assert image.getpixel((0, 0)) == (255, 0, 0)


def test_a_large_image_is_scaled_down(tmp_path: Path) -> None:
    block = image_block(_save(Image.new("RGB", (4000, 1000)), tmp_path / "a.png"))
    assert _decode(block).size == (MAX_IMAGE_EDGE, MAX_IMAGE_EDGE // 4)


def test_accepts_bytes(tmp_path: Path) -> None:
    path = _save(Image.new("RGB", (40, 20)), tmp_path / "a.png")
    assert image_block(path.read_bytes()) == image_block(path)


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "I;16", "F"])
def test_any_color_mode(tmp_path: Path, mode: str) -> None:
    """TIFF takes them all; most are modes PNG or the providers don't."""
    suffix = "png" if mode == "P" else "tiff"
    block = image_block(_save(Image.new(mode, (40, 20)), tmp_path / f"a.{suffix}"))
    assert _decode(block).mode in {"L", "RGB", "RGBA"}


@pytest.mark.parametrize("mode", ["I;16", "I", "F"])
def test_values_beyond_8_bits_are_stretched_to_grays(tmp_path: Path, mode: str) -> None:
    """Clipped to 255, a 16-bit scan would be all white."""
    image = Image.new(mode, (3, 1))
    for x, value in enumerate((20_000, 40_000, 60_000)):
        image.putpixel((x, 0), value)
    shown = _decode(image_block(_save(image, tmp_path / "a.tiff")))
    assert [shown.getpixel((x, 0)) for x in range(3)] == pytest.approx([0, 127, 255], abs=1)


def test_keeps_transparency(tmp_path: Path) -> None:
    block = image_block(_save(Image.new("RGBA", (4, 4), (0, 0, 0, 0)), tmp_path / "a.png"))
    assert _decode(block).getpixel((0, 0)) == (0, 0, 0, 0)


def test_a_photo_is_turned_upright(tmp_path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotated by 90 degrees
    path = _save(Image.new("RGB", (40, 20)), tmp_path / "a.jpg", exif=exif)
    assert _decode(image_block(path)).size == (20, 40)


def test_an_image_too_big_as_png_is_sent_as_jpeg(tmp_path: Path) -> None:
    """Providers refuse images over a few megabytes, and noise doesn't compress."""
    edge = MAX_IMAGE_EDGE
    noise = Image.frombytes("RGB", (edge, edge), os.urandom(edge * edge * 3))
    block = image_block(_save(noise, tmp_path / "a.png"))
    assert block["mime_type"] == "image/jpeg"
    assert len(base64.b64decode(block["base64"])) <= MAX_IMAGE_BYTES
    assert _decode(block).size == (edge, edge)


@pytest.mark.parametrize(
    "content", [b"", b"x,y\n1,2\n", b"<svg xmlns='http://www.w3.org/2000/svg'/>"]
)
def test_not_an_image(content: bytes) -> None:
    with pytest.raises(ValueError, match="image"):
        image_block(content)


def test_a_truncated_image(tmp_path: Path) -> None:
    noise = Image.frombytes("RGB", (200, 200), os.urandom(120_000))
    content = _save(noise, tmp_path / "a.png").read_bytes()
    with pytest.raises(ValueError, match="image"):
        image_block(content[: len(content) // 2])


def test_images_are_replaced_with_a_note_where_they_were() -> None:
    text = {"type": "text", "text": "Image a.png"}
    seen = {"type": "image", "base64": "aGk=", "mime_type": "image/png"}
    linked = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    plain = HumanMessage("hello")
    messages = [plain, HumanMessage([text, seen, linked, "and?"])]

    kept, changed = without_images(messages)
    assert kept is plain
    first, note, other_note, last = changed.content
    assert (first, last) == (text, "and?")
    assert note == other_note and "can't view images" in note["text"]
    assert messages[1].content[1] == seen  # the original is left as it was
