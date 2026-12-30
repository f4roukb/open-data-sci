"""Images as content blocks for the model."""

import base64
import io
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import BaseMessage
from PIL import Image, ImageOps

# The longest side of an image as the model sees it: models scale larger
# images down anyway, at the cost of more tokens.
MAX_IMAGE_EDGE = 1568
# Providers refuse images over a few megabytes (5 MB once base64-encoded, for some).
MAX_IMAGE_BYTES = 3_750_000


def image_block(source: Path | bytes) -> dict[str, Any]:
    """The image at (or in) *source* as a content block, scaled down to fit ``MAX_IMAGE_EDGE``.

    It is sent as PNG, or as JPEG when the PNG is over ``MAX_IMAGE_BYTES`` (photos).

    Raises:
        ValueError: if *source* is not an image Pillow can read.
    """
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as opened:
            image = ImageOps.exif_transpose(opened)
            if image.mode == "F" or image.mode.startswith("I"):
                image = _stretch_to_grays(image)
            elif image.mode not in {"L", "RGB", "RGBA"}:
                image = image.convert("RGBA" if image.has_transparency_data else "RGB")
            image.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))
    # Pillow raises SyntaxError for some broken files.
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"not a readable image: {exc}") from exc
    mime_type, data = "image/png", _encode(image, "PNG", optimize=True)
    if len(data) > MAX_IMAGE_BYTES:
        mime_type, data = "image/jpeg", _encode(image.convert("RGB"), "JPEG", quality=85)
    return {
        "type": "image",
        "base64": base64.b64encode(data).decode("ascii"),
        "mime_type": mime_type,
    }


def without_images(messages: list[BaseMessage]) -> list[BaseMessage]:
    """*messages* with a note in place of each image, for a model that can't view them."""
    note = {"type": "text", "text": "(Image not shown: you can't view images.)"}
    return [
        m.model_copy(
            update={"content": [note if _is_image(block) else block for block in m.content]}
        )
        if isinstance(m.content, list)
        else m
        for m in messages
    ]


def _is_image(block: str | dict[str, Any]) -> bool:
    return isinstance(block, dict) and block.get("type") in {"image", "image_url"}


def _stretch_to_grays(image: Image.Image) -> Image.Image:
    """*image*, whose values go beyond 8 bits, with its range of values spread over the grays."""
    image = image.convert("F")
    low, high = cast(tuple[float, float], image.getextrema())  # one band
    scale = 255 / ((high - low) or 1)
    return image.point(lambda value: value * scale - low * scale).convert("L")


def _encode(image: Image.Image, image_format: str, **options: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format, **options)
    return buffer.getvalue()
