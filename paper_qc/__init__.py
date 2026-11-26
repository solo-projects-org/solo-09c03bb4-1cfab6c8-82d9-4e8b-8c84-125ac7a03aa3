"""Paper black-spot quality-control Flask application package."""

from .core import (
    AnalysisResult,
    BudgetError,
    Rect,
    Tile,
    ensure_budget,
    infer_full,
    infer_full_logits,
    infer_tiled,
    minimum_required_rect,
    normalize_budget,
    output_block_source_rect,
    pixel_source_rect,
    plan_tiles,
)

__all__ = [
    "AnalysisResult",
    "BudgetError",
    "Rect",
    "Tile",
    "ensure_budget",
    "infer_full",
    "infer_full_logits",
    "infer_tiled",
    "minimum_required_rect",
    "normalize_budget",
    "output_block_source_rect",
    "pixel_source_rect",
    "plan_tiles",
]
