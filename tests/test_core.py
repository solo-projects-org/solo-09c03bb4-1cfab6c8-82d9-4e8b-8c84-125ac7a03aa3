import numpy as np
import pytest

from paper_qc.core import (
    BudgetError,
    infer_full,
    infer_tiled,
    minimum_required_rect,
    output_block_source_rect,
    pixel_source_rect,
    plan_tiles,
)


@pytest.mark.parametrize("height", range(1, 17))
@pytest.mark.parametrize("width", range(1, 17))
def test_tiled_mask_is_pixel_identical_for_small_shapes(height, width):
    rng = np.random.default_rng(height * 1009 + width)
    image = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    required = minimum_required_rect(height, width).pixels

    result = infer_tiled(image, required)

    assert result.exact_match is True
    assert np.array_equal(result.mask, infer_full(image))
    assert result.largest_source.pixels <= required


@pytest.mark.parametrize("shape", [(49, 65), (64, 64), (101, 100), (127, 129), (1, 80), (80, 1)])
@pytest.mark.parametrize("budget", [25, 64, 256, 1024, 4096, 10**9])
def test_tiled_matches_full_and_respects_budget(shape, budget):
    height, width = shape
    rng = np.random.default_rng(height * 10000 + width + budget)
    image = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    required = minimum_required_rect(height, width).pixels

    if budget < required:
        with pytest.raises(BudgetError):
            infer_tiled(image, budget)
        return

    result = infer_tiled(image, budget)
    assert result.exact_match is True
    assert np.array_equal(result.mask, infer_full(image))
    assert result.max_input_pixels <= budget
    for tile in result.tiles:
        assert tile.source.pixels <= budget


def test_large_image_uses_one_tile_when_full_image_fits():
    image = np.zeros((31, 41), dtype=np.uint8)
    result = infer_tiled(image, 31 * 41)
    assert result.tile_count == 1
    assert result.tiles[0].source.as_tuple() == (0, 31, 0, 41)
    assert result.max_input_pixels == 31 * 41


def test_budget_below_minimum_reports_concrete_requirement():
    required = minimum_required_rect(80, 100)
    assert required.shape == (5, 5)
    assert required.pixels == 25

    with pytest.raises(BudgetError) as exc_info:
        plan_tiles(80, 100, 24)
    assert exc_info.value.required_pixels == 25
    assert "25" in str(exc_info.value)


def test_source_rectangles_are_minimal_and_clipped_at_borders():
    # Interior pixels have a five-pixel span in each direction.
    rect = pixel_source_rect(20, 30, 80, 100)
    assert rect.height == 5
    assert rect.width == 5

    # Whole output needs exactly the whole original image.
    whole = output_block_source_rect(0, 49, 0, 65, 49, 65)
    assert whole.as_tuple() == (0, 49, 0, 65)

    # Adjacent block context is contiguous and includes overlap.
    left = output_block_source_rect(0, 24, 0, 32, 49, 65)
    right = output_block_source_rect(24, 49, 32, 65, 49, 65)
    assert left.pixels <= 1024
    assert right.pixels <= 1024
    assert left.r1 > 24  # context below output block
    assert right.r0 < 24  # context above output block
    assert left.c1 > 32
    assert right.c0 < 32
