"""Create the deterministic sample with a black spot crossing tile borders.

Run:
    PYTHONPATH=/tmp/gsb-pylibs python scripts/create_sample.py
or, with project dependencies installed:
    python scripts/create_sample.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sample" / "black_spot_cross_tile.png"

WIDTH = 65   # odd width
HEIGHT = 49  # odd height
# With budget=1024 the deterministic planner splits at column 32 and row 24.
CENTER_X = 32
CENTER_Y = 24


def main() -> None:
    rng = np.random.default_rng(20261126)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]

    # Bright but slightly uneven paper, with very mild sensor grain.
    paper = 244.0 - 0.055 * x - 0.04 * y
    paper += 2.0 * np.sin(x / 8.0) + 1.4 * np.cos(y / 6.0)
    paper += rng.normal(0.0, 1.8, size=(HEIGHT, WIDTH))
    gray = np.clip(paper, 225, 255).astype(np.uint8)

    image = Image.fromarray(gray, mode="L").convert("RGB")
    draw = ImageDraw.Draw(image)

    # Irregular dark spot centered on the four-tile junction.
    draw.ellipse(
        [CENTER_X - 9, CENTER_Y - 7, CENTER_X + 8, CENTER_Y + 6],
        fill=(18, 18, 18),
    )
    draw.ellipse(
        [CENTER_X - 4, CENTER_Y - 9, CENTER_X + 5, CENTER_Y + 8],
        fill=(28, 28, 28),
    )
    draw.polygon(
        [
            (CENTER_X - 8, CENTER_Y - 1),
            (CENTER_X - 13, CENTER_Y + 2),
            (CENTER_X - 7, CENTER_Y + 5),
            (CENTER_X - 2, CENTER_Y + 3),
        ],
        fill=(35, 35, 35),
    )
    draw.ellipse([CENTER_X + 7, CENTER_Y + 2, CENTER_X + 13, CENTER_Y + 8], fill=(42, 42, 42))

    # Save as grayscale PNG.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.convert("L").save(OUT, format="PNG", optimize=True)
    print(f"wrote {OUT} ({WIDTH}x{HEIGHT})")


if __name__ == "__main__":
    main()
