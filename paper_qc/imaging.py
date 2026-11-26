"""Image decoding and PNG rendering helpers."""

from __future__ import annotations

import io
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw

from .core import Rect, Tile


def load_gray(source) -> np.ndarray:
    """Decode an uploaded image into a 2-D uint8 grayscale array."""
    if hasattr(source, "read"):
        source.seek(0)
        data = source.read()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        # Path-like input.
        with open(source, "rb") as handle:
            data = handle.read()

    with Image.open(io.BytesIO(data)) as image:
        image.load()
        gray = image.convert("L")
        return np.asarray(gray, dtype=np.uint8)


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def gray_to_png(gray: np.ndarray) -> bytes:
    return _png_bytes(Image.fromarray(gray.astype(np.uint8, copy=False), mode="L"))


def mask_to_png(mask: np.ndarray) -> bytes:
    """White pixels denote detected black spots."""
    visible = (np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
    return _png_bytes(Image.fromarray(visible, mode="L"))


def overlay_to_png(
    gray: np.ndarray,
    mask: np.ndarray,
    tiles: Optional[Iterable[Tile]] = None,
    largest_source: Optional[Rect] = None,
) -> bytes:
    """Render red mask overlay, blue output-tile borders and green max context."""
    gray_u8 = np.asarray(gray, dtype=np.uint8)
    rgb = np.repeat(gray_u8[:, :, None], 3, axis=2).astype(np.float64)

    mask_bool = np.asarray(mask, dtype=bool)
    red = np.array([235.0, 45.0, 45.0], dtype=np.float64)
    alpha = 0.48
    rgb[mask_bool] = (1.0 - alpha) * rgb[mask_bool] + alpha * red
    image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")

    line_width = max(1, min(image.size) // 180)
    draw = ImageDraw.Draw(image)

    if tiles is not None:
        blue = (30, 120, 255)
        for tile in tiles:
            out = tile.output
            draw.rectangle(
                [out.c0, out.r0, out.c1 - 1, out.r1 - 1],
                outline=blue,
                width=line_width,
            )

    if largest_source is not None:
        green = (0, 190, 90)
        draw.rectangle(
            [
                largest_source.c0,
                largest_source.r0,
                largest_source.c1 - 1,
                largest_source.r1 - 1,
            ],
            outline=green,
            width=max(line_width + 1, 2),
        )

    return _png_bytes(image)


def png_data_uri(png_bytes: bytes) -> str:
    import base64

    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
