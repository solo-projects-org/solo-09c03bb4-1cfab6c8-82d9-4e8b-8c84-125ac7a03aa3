"""NumPy model and exact context-aware tiling for paper black-spot QC.

The model is intentionally small and deterministic:

1. 3x3 convolution, stride 2, one zero pad, followed by ReLU.
2. Nearest-neighbour x2 upsample and top/left crop back to the image size.
3. 3x3 convolution, stride 1, one zero pad.
4. Positive final logits are black-spot pixels.

Tiles are described by an *output* rectangle and the minimum axis-aligned
*source* rectangle needed to calculate every output pixel in it.  The source
rectangle includes surrounding image context.  The coordinate-aware tile
routines preserve the global stride-2 phase, so odd dimensions and odd tile
origins match whole-image inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

_DTYPE = np.float64

# Fixed weights.  Pixels are converted to "darkness" in [0, 1] before the
# padded convolutions, so zero padding means paper-white / no dark signal.
# The first kernel is a local average darkness minus a fixed paper threshold.
# The second layer is a small positive neighbourhood accumulator; a positive
# result marks a black-spot pixel.
W1 = np.ones((3, 3), dtype=_DTYPE) / 9.0
B1 = _DTYPE(-0.22)

W2 = np.ones((3, 3), dtype=_DTYPE) / 9.0
B2 = _DTYPE(0.0)


class BudgetError(ValueError):
    """Raised when the budget cannot cover even one output pixel's context."""

    def __init__(
        self,
        message: str,
        *,
        budget: Optional[int] = None,
        required_pixels: Optional[int] = None,
        required_shape: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__(message)
        self.budget = budget
        self.required_pixels = required_pixels
        self.required_shape = required_shape


@dataclass(frozen=True)
class Rect:
    """Half-open integer rectangle [r0:r1) x [c0:c1)."""

    r0: int
    r1: int
    c0: int
    c1: int

    def __post_init__(self) -> None:
        if not (0 <= self.r0 < self.r1 and 0 <= self.c0 < self.c1):
            raise ValueError(f"invalid half-open rectangle: {self!r}")

    @property
    def height(self) -> int:
        return self.r1 - self.r0

    @property
    def width(self) -> int:
        return self.c1 - self.c0

    @property
    def pixels(self) -> int:
        return self.height * self.width

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.height, self.width)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.r0, self.r1, self.c0, self.c1)


@dataclass(frozen=True)
class Tile:
    index: int
    output: Rect
    source: Rect


@dataclass
class AnalysisResult:
    mask: np.ndarray
    tiles: List[Tile]
    budget: int
    minimum_rect: Rect
    largest_source: Rect
    exact_match: bool
    full_mask: Optional[np.ndarray] = None

    @property
    def tile_count(self) -> int:
        return len(self.tiles)

    @property
    def max_input_pixels(self) -> int:
        return self.largest_source.pixels


def preprocess(gray: np.ndarray) -> np.ndarray:
    """Convert a grayscale uint8 image to float64 darkness in [0, 1]."""
    arr = np.asarray(gray)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image is empty")

    values = arr.astype(_DTYPE, copy=False)
    if arr.dtype == np.uint8:
        values = values / 255.0
    elif np.nanmax(values) > 1.0:
        # Tolerate decoded float images expressed on the 0..255 scale.
        values = values / 255.0
    return 1.0 - values


def conv2d_3x3(
    x: np.ndarray,
    kernel: np.ndarray,
    bias: float = 0.0,
    stride: int = 1,
) -> np.ndarray:
    """Same-padded 3x3 convolution with explicit kernel accumulation order."""
    if stride not in (1, 2):
        raise ValueError("this implementation supports stride 1 or 2")
    x = np.asarray(x, dtype=_DTYPE)
    kernel = np.asarray(kernel, dtype=_DTYPE)
    if x.ndim != 2 or kernel.shape != (3, 3):
        raise ValueError("expected 2-D input and a 3x3 kernel")

    h, w = x.shape
    out_h = (h + 2 - 3) // stride + 1
    out_w = (w + 2 - 3) // stride + 1
    if out_h <= 0 or out_w <= 0:
        raise ValueError("input is too small for a 3x3 convolution")

    padded = np.pad(x, pad_width=1, mode="constant", constant_values=0.0)
    y = np.full((out_h, out_w), _DTYPE(bias), dtype=_DTYPE)

    # Deliberate kh/kw order is part of the bitwise-equivalence strategy.
    for kh in range(3):
        row_slice = slice(kh, kh + stride * out_h, stride)
        for kw in range(3):
            col_slice = slice(kw, kw + stride * out_w, stride)
            y += kernel[kh, kw] * padded[row_slice, col_slice]
    return y


def infer_full_logits(gray: np.ndarray) -> np.ndarray:
    """Run the fixed model over the complete image and return final logits."""
    h, w = np.asarray(gray).shape[:2]
    x = preprocess(gray)

    conv1 = conv2d_3x3(x, W1, B1, stride=2)
    relu1 = np.maximum(conv1, 0.0)

    upsampled = np.repeat(np.repeat(relu1, 2, axis=0), 2, axis=1)
    # Top/left crop: odd dimensions leave one extra repeated row/column on
    # the bottom/right before cropping back to the original shape.
    upsampled = upsampled[:h, :w]

    return conv2d_3x3(upsampled, W2, B2, stride=1)


def infer_full(gray: np.ndarray) -> np.ndarray:
    """Whole-image boolean black-spot mask."""
    return infer_full_logits(gray) > 0.0


def _feature_interval(r0: int, r1: int, n: int) -> Tuple[int, int]:
    """Half-open nearest-upsampled/conv1 feature interval for output rows."""
    if not (0 <= r0 < r1 <= n):
        raise ValueError(f"invalid output interval [{r0}, {r1}) for n={n}")

    # Conv2 uses upsampled coordinates r-1, r, r+1.  Out-of-image coordinates
    # are zero padding and therefore do not imply a feature dependency.
    up_min = max(0, r0 - 1)
    up_max_inclusive = min(n - 1, r1)
    f0 = up_min // 2
    f1 = up_max_inclusive // 2 + 1
    return f0, f1


def _source_interval_from_feature(f0: int, f1: int, n: int) -> Tuple[int, int]:
    """Original-image interval used by a half-open stride-2 feature interval."""
    start = max(0, 2 * f0 - 1)
    end = min(n, 2 * f1)
    return start, end


def output_block_source_rect(
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    height: int,
    width: int,
) -> Rect:
    """Minimum original-image rectangle needed for an output block."""
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")

    fr0, fr1 = _feature_interval(r0, r1, height)
    fc0, fc1 = _feature_interval(c0, c1, width)
    sr0, sr1 = _source_interval_from_feature(fr0, fr1, height)
    sc0, sc1 = _source_interval_from_feature(fc0, fc1, width)
    return Rect(sr0, sr1, sc0, sc1)


def pixel_source_rect(r: int, c: int, height: int, width: int) -> Rect:
    """Minimum source rectangle for one output pixel."""
    return output_block_source_rect(r, r + 1, c, c + 1, height, width)


def minimum_required_rect(height: int, width: int) -> Rect:
    """Return a largest minimum per-output-pixel source rectangle.

    Row and column spans are independent, so the worst area is the product of
    the worst one-dimensional spans.  Only O(height + width) candidate
    coordinates are inspected.
    """
    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")

    best_r = max(range(height), key=lambda r: pixel_source_rect(r, 0, height, width).height)
    best_c = max(range(width), key=lambda c: pixel_source_rect(0, c, height, width).width)
    return pixel_source_rect(best_r, best_c, height, width)


def normalize_budget(budget: object) -> int:
    """Parse a user-supplied pixel budget into a positive Python int."""
    if isinstance(budget, bool):
        raise ValueError("budget must be a positive integer")
    if isinstance(budget, int):
        value = budget
    elif isinstance(budget, float):
        if not np.isfinite(budget) or not budget.is_integer():
            raise ValueError("budget must be a whole number of pixels")
        value = int(budget)
    elif isinstance(budget, str):
        text = budget.strip().replace(",", "")
        if not text:
            raise ValueError("budget is required")
        try:
            value = int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError as exc:
                raise ValueError("budget must be a positive integer") from exc
            if not np.isfinite(number) or not number.is_integer():
                raise ValueError("budget must be a whole number of pixels")
            value = int(number)
    else:
        try:
            value = int(budget)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("budget must be a positive integer") from exc

    if value <= 0:
        raise ValueError("budget must be greater than zero")
    return value


def ensure_budget(height: int, width: int, budget: object) -> Tuple[int, Rect]:
    value = normalize_budget(budget)
    required = minimum_required_rect(height, width)
    if value < required.pixels:
        raise BudgetError(
            (
                f"预算不足：每个输出像素所需的最小原图上下文最大为 "
                f"{required.height}×{required.width}={required.pixels} 像素，"
                f"而当前上限只有 {value} 像素。"
            ),
            budget=value,
            required_pixels=required.pixels,
            required_shape=required.shape,
        )
    return value, required


def plan_tiles(height: int, width: int, budget: object) -> List[Tile]:
    """Build a deterministic recursive tile plan whose source rects fit."""
    value, _ = ensure_budget(height, width, budget)
    tiles: List[Tile] = []
    next_index = 0

    def add_or_split(r0: int, r1: int, c0: int, c1: int) -> None:
        nonlocal next_index
        output = Rect(r0, r1, c0, c1)
        source = output_block_source_rect(r0, r1, c0, c1, height, width)

        if source.pixels <= value:
            tiles.append(Tile(next_index, output, source))
            next_index += 1
            return

        out_h = r1 - r0
        out_w = c1 - c0
        if out_h == 1 and out_w == 1:
            # This should be unreachable after ensure_budget, but keeps the
            # planner safe if called from another path.
            raise BudgetError(
                "budget is smaller than the minimum source rectangle",
                budget=value,
                required_pixels=source.pixels,
                required_shape=source.shape,
            )

        # Split the physically larger context axis when both choices exist.
        if out_h > 1 and (out_w == 1 or source.height >= source.width):
            mid = (r0 + r1) // 2
            add_or_split(r0, mid, c0, c1)
            add_or_split(mid, r1, c0, c1)
        elif out_w > 1:
            mid = (c0 + c1) // 2
            add_or_split(r0, r1, c0, mid)
            add_or_split(r0, r1, mid, c1)
        else:  # pragma: no cover - defensive recursion termination
            mid = (r0 + r1) // 2
            add_or_split(r0, mid, c0, c1)
            add_or_split(mid, r1, c0, c1)

    add_or_split(0, height, 0, width)
    return tiles


def _conv1_for_tile(
    darkness: np.ndarray,
    source: Rect,
    feature_r0: int,
    feature_r1: int,
    feature_c0: int,
    feature_c1: int,
    height: int,
    width: int,
) -> np.ndarray:
    """Coordinate-aware stride-2 convolution using only one source tile."""
    tile = darkness[source.r0 : source.r1, source.c0 : source.c1]
    ah = feature_r1 - feature_r0
    aw = feature_c1 - feature_c0
    conv1 = np.full((ah, aw), B1, dtype=_DTYPE)

    row_indices = np.arange(ah, dtype=np.int64)
    col_indices = np.arange(aw, dtype=np.int64)

    for kh in range(3):
        global_rows = 2 * feature_r0 - 1 + kh + 2 * row_indices
        row_valid = (global_rows >= 0) & (global_rows < height)
        local_rows = global_rows - source.r0

        valid_r = np.flatnonzero(row_valid)
        tile_rows = local_rows[valid_r]
        if valid_r.size:
            if np.any((tile_rows < 0) | (tile_rows >= source.height)):
                raise RuntimeError("tile source rectangle omitted a conv1 row")

        for kw in range(3):
            global_cols = 2 * feature_c0 - 1 + kw + 2 * col_indices
            col_valid = (global_cols >= 0) & (global_cols < width)
            local_cols = global_cols - source.c0
            valid_c = np.flatnonzero(col_valid)
            tile_cols = local_cols[valid_c]
            if valid_c.size:
                if np.any((tile_cols < 0) | (tile_cols >= source.width)):
                    raise RuntimeError("tile source rectangle omitted a conv1 column")

            values = np.zeros((ah, aw), dtype=_DTYPE)
            if valid_r.size and valid_c.size:
                values[np.ix_(valid_r, valid_c)] = tile[
                    np.ix_(tile_rows, tile_cols)
                ]
            conv1 += W1[kh, kw] * values

    return np.maximum(conv1, 0.0)


def _conv2_for_output_block(
    relu1: np.ndarray,
    feature_r0: int,
    feature_c0: int,
    output: Rect,
    height: int,
    width: int,
) -> np.ndarray:
    """Coordinate-aware nearest mapping and stride-1 convolution."""
    oh = output.height
    ow = output.width
    logits = np.full((oh, ow), B2, dtype=_DTYPE)
    feature_h, feature_w = relu1.shape

    out_rows = output.r0 + np.arange(oh, dtype=np.int64)
    out_cols = output.c0 + np.arange(ow, dtype=np.int64)

    for kh in range(3):
        up_rows = out_rows + kh - 1
        row_valid = (up_rows >= 0) & (up_rows < height)
        feature_rows = up_rows // 2 - feature_r0
        valid_r = np.flatnonzero(row_valid)
        local_feature_rows = feature_rows[valid_r]
        if valid_r.size and np.any(
            (local_feature_rows < 0) | (local_feature_rows >= feature_h)
        ):
            raise RuntimeError("feature rectangle omitted a conv2 row")

        for kw in range(3):
            up_cols = out_cols + kw - 1
            col_valid = (up_cols >= 0) & (up_cols < width)
            feature_cols = up_cols // 2 - feature_c0
            valid_c = np.flatnonzero(col_valid)
            local_feature_cols = feature_cols[valid_c]
            if valid_c.size and np.any(
                (local_feature_cols < 0) | (local_feature_cols >= feature_w)
            ):
                raise RuntimeError("feature rectangle omitted a conv2 column")

            values = np.zeros((oh, ow), dtype=_DTYPE)
            if valid_r.size and valid_c.size:
                values[np.ix_(valid_r, valid_c)] = relu1[
                    np.ix_(local_feature_rows, local_feature_cols)
                ]
            logits += W2[kh, kw] * values

    return logits


def _batched_conv1_for_tiles(
    darkness: np.ndarray,
    tiles: List[Tile],
    feature_rects: List[Tuple[int, int, int, int]],
    height: int,
    width: int,
) -> np.ndarray:
    """Batched coordinate-aware stride-2 convolution for equal-shape tiles."""
    k_count = len(tiles)
    source_h = tiles[0].source.height
    source_w = tiles[0].source.width
    fr0 = np.asarray([feature_rects[i][0] for i in range(k_count)], dtype=np.int64)
    fr1 = np.asarray([feature_rects[i][1] for i in range(k_count)], dtype=np.int64)
    fc0 = np.asarray([feature_rects[i][2] for i in range(k_count)], dtype=np.int64)
    fc1 = np.asarray([feature_rects[i][3] for i in range(k_count)], dtype=np.int64)
    sr0 = np.asarray([tile.source.r0 for tile in tiles], dtype=np.int64)
    sc0 = np.asarray([tile.source.c0 for tile in tiles], dtype=np.int64)

    ah = int(fr1[0] - fr0[0])
    aw = int(fc1[0] - fc0[0])
    if np.any((fr1 - fr0) != ah) or np.any((fc1 - fc0) != aw):
        raise ValueError("batched conv1 received inconsistent feature shapes")

    batch = np.empty((k_count, source_h, source_w), dtype=_DTYPE)
    for k, tile in enumerate(tiles):
        batch[k] = darkness[
            tile.source.r0 : tile.source.r1,
            tile.source.c0 : tile.source.c1,
        ]

    conv1 = np.full((k_count, ah, aw), B1, dtype=_DTYPE)
    kk = np.arange(k_count, dtype=np.int64)[:, None, None]

    for kh in range(3):
        global_rows = (
            2 * fr0[:, None] - 1 + kh + 2 * np.arange(ah, dtype=np.int64)[None, :]
        )
        row_valid = (global_rows >= 0) & (global_rows < height)
        local_rows = global_rows - sr0[:, None]
        row_clip = np.clip(local_rows, 0, source_h - 1)

        for kw in range(3):
            global_cols = (
                2 * fc0[:, None] - 1 + kw + 2 * np.arange(aw, dtype=np.int64)[None, :]
            )
            col_valid = (global_cols >= 0) & (global_cols < width)
            local_cols = global_cols - sc0[:, None]
            col_clip = np.clip(local_cols, 0, source_w - 1)

            gathered = batch[kk, row_clip[:, :, None], col_clip[:, None, :]]
            valid = row_valid[:, :, None] & col_valid[:, None, :]
            values = np.where(valid, gathered, _DTYPE(0.0))
            conv1 += W1[kh, kw] * values

    return np.maximum(conv1, 0.0)


def _batched_conv2_for_tiles(
    relu1: np.ndarray,
    tiles: List[Tile],
    feature_rects: List[Tuple[int, int, int, int]],
    height: int,
    width: int,
) -> np.ndarray:
    """Batched coordinate-aware nearest mapping and stride-1 convolution."""
    k_count = len(tiles)
    oh = tiles[0].output.height
    ow = tiles[0].output.width
    fh = relu1.shape[1]
    fw = relu1.shape[2]

    fr0 = np.asarray([item[0] for item in feature_rects], dtype=np.int64)
    fc0 = np.asarray([item[2] for item in feature_rects], dtype=np.int64)
    out_r0 = np.asarray([tile.output.r0 for tile in tiles], dtype=np.int64)
    out_c0 = np.asarray([tile.output.c0 for tile in tiles], dtype=np.int64)

    logits = np.full((k_count, oh, ow), B2, dtype=_DTYPE)
    kk = np.arange(k_count, dtype=np.int64)[:, None, None]

    for kh in range(3):
        up_rows = out_r0[:, None] + np.arange(oh, dtype=np.int64)[None, :] + kh - 1
        row_valid = (up_rows >= 0) & (up_rows < height)
        feature_rows = up_rows // 2 - fr0[:, None]
        feature_rows_clip = np.clip(feature_rows, 0, fh - 1)

        for kw in range(3):
            up_cols = out_c0[:, None] + np.arange(ow, dtype=np.int64)[None, :] + kw - 1
            col_valid = (up_cols >= 0) & (up_cols < width)
            feature_cols = up_cols // 2 - fc0[:, None]
            feature_cols_clip = np.clip(feature_cols, 0, fw - 1)

            gathered = relu1[
                kk,
                feature_rows_clip[:, :, None],
                feature_cols_clip[:, None, :],
            ]
            valid = row_valid[:, :, None] & col_valid[:, None, :]
            values = np.where(valid, gathered, _DTYPE(0.0))
            logits += W2[kh, kw] * values

    return logits


def infer_tiled(gray: np.ndarray, budget: object) -> AnalysisResult:
    """Infer a mask using context-aware tiles and compare to full inference."""
    arr = np.asarray(gray)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale image, got shape {arr.shape}")
    height, width = arr.shape

    value, minimum_rect = ensure_budget(height, width, budget)
    tiles = plan_tiles(height, width, value)
    darkness = preprocess(arr)
    mask = np.zeros((height, width), dtype=bool)

    largest_source = tiles[0].source if tiles else minimum_rect

    if len(tiles) <= 8:
        # Simple readable path for one or a few large blocks.
        for tile in tiles:
            out = tile.output
            fr0, fr1 = _feature_interval(out.r0, out.r1, height)
            fc0, fc1 = _feature_interval(out.c0, out.c1, width)
            relu1 = _conv1_for_tile(
                darkness,
                tile.source,
                fr0,
                fr1,
                fc0,
                fc1,
                height,
                width,
            )
            logits = _conv2_for_output_block(
                relu1,
                fr0,
                fc0,
                out,
                height,
                width,
            )
            mask[out.r0 : out.r1, out.c0 : out.c1] = logits > 0.0
    else:
        # Group geometrically identical work.  This keeps the minimum-budget
        # case (usually one output pixel per tile) fast by vectorizing across
        # tiles.
        groups: Dict[Tuple[int, int, int, int, int, int], List[int]] = {}
        feature_rect_by_tile: List[Tuple[int, int, int, int]] = []
        for tile in tiles:
            out = tile.output
            fr0, fr1 = _feature_interval(out.r0, out.r1, height)
            fc0, fc1 = _feature_interval(out.c0, out.c1, width)
            feature_rect_by_tile.append((fr0, fr1, fc0, fc1))
            key = (
                tile.source.height,
                tile.source.width,
                fr1 - fr0,
                fc1 - fc0,
                out.height,
                out.width,
            )
            groups.setdefault(key, []).append(tile.index)

        for key, indices in groups.items():
            source_pixels = max(1, key[0] * key[1])
            chunk_size = max(1, min(8192, 4_000_000 // source_pixels))
            for start in range(0, len(indices), chunk_size):
                chunk_indices = indices[start : start + chunk_size]
                chunk_tiles = [tiles[i] for i in chunk_indices]
                chunk_features = [feature_rect_by_tile[i] for i in chunk_indices]

                relu1 = _batched_conv1_for_tiles(
                    darkness,
                    chunk_tiles,
                    chunk_features,
                    height,
                    width,
                )
                logits = _batched_conv2_for_tiles(
                    relu1,
                    chunk_tiles,
                    chunk_features,
                    height,
                    width,
                )

                for k, tile in enumerate(chunk_tiles):
                    out = tile.output
                    mask[out.r0 : out.r1, out.c0 : out.c1] = logits[k] > 0.0

    for tile in tiles:
        if tile.source.pixels > largest_source.pixels:
            largest_source = tile.source

    full_mask = infer_full(arr)
    exact_match = bool(np.array_equal(mask, full_mask))
    if not exact_match:
        mismatch = int(np.count_nonzero(mask != full_mask))
        raise AssertionError(f"tiled inference differs from full inference at {mismatch} pixels")

    return AnalysisResult(
        mask=mask,
        tiles=tiles,
        budget=value,
        minimum_rect=minimum_rect,
        largest_source=largest_source,
        exact_match=exact_match,
        full_mask=full_mask,
    )
