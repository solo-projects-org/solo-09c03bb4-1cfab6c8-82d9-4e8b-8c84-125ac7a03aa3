"""Flask web UI and JSON API for context-aware paper QC tiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request, send_file

from .core import BudgetError, infer_tiled
from .imaging import (
    gray_to_png,
    mask_to_png,
    overlay_to_png,
    png_data_uri,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = PROJECT_ROOT / "sample" / "black_spot_cross_tile.png"
DEFAULT_BUDGET = 1024
MAX_UPLOAD_BYTES = 16 * 1024 * 1024


def _rect_json(rect) -> Dict[str, Any]:
    return {
        "r0": rect.r0,
        "r1": rect.r1,
        "c0": rect.c0,
        "c1": rect.c1,
        "width": rect.width,
        "height": rect.height,
        "pixels": rect.pixels,
    }


def _tile_json(tile) -> Dict[str, Any]:
    return {
        "index": tile.index,
        "output": _rect_json(tile.output),
        "source": _rect_json(tile.source),
    }


def _load_request_gray(use_sample: bool):
    if use_sample:
        if not SAMPLE_PATH.exists():
            raise FileNotFoundError(f"built-in sample is missing: {SAMPLE_PATH}")
        return _load_path_gray(SAMPLE_PATH)

    upload = request.files.get("image") or request.files.get("file")
    if upload is None or not upload.filename:
        raise ValueError("请选择一张灰度巡检图。")
    from .imaging import load_gray

    return load_gray(upload)


def _load_path_gray(path: Path):
    from .imaging import load_gray

    return load_gray(path)


def _budget_from_form() -> str:
    return (
        request.form.get("pixel_budget")
        or request.form.get("budget")
        or request.form.get("max_pixels")
        or str(DEFAULT_BUDGET)
    )


def _analyze_payload(gray, budget_value: str, *, as_data_uri: bool) -> Dict[str, Any]:
    result = infer_tiled(gray, budget_value)

    mask_png = mask_to_png(result.mask)
    # Drawing hundreds of thousands of minimum-budget borders is both slow and
    # visually meaningless; draw borders only for comprehensible tile counts.
    draw_tiles = result.tiles if result.tile_count <= 500 else None
    overlay_png = overlay_to_png(
        gray,
        result.mask,
        tiles=draw_tiles,
        largest_source=result.largest_source,
    )
    original_png = gray_to_png(gray)

    # The algorithm may create hundreds of thousands of minimum-budget tiles;
    # only serialize a preview for HTML/JSON consumers.
    preview_limit = 100
    tile_preview = [_tile_json(tile) for tile in result.tiles[:preview_limit]]

    if as_data_uri:
        images = {
            "original": png_data_uri(original_png),
            "mask": png_data_uri(mask_png),
            "overlay": png_data_uri(overlay_png),
        }
    else:
        import base64

        images = {
            "original_png_base64": base64.b64encode(original_png).decode("ascii"),
            "mask_png_base64": base64.b64encode(mask_png).decode("ascii"),
            "overlay_png_base64": base64.b64encode(overlay_png).decode("ascii"),
        }

    return {
        "ok": True,
        "width": int(gray.shape[1]),
        "height": int(gray.shape[0]),
        "budget": result.budget,
        "required_pixels": result.minimum_rect.pixels,
        "minimum_required_pixels": result.minimum_rect.pixels,
        "minimum_required_shape": list(result.minimum_rect.shape),
        "tile_count": result.tile_count,
        "tile_boundaries_drawn": result.tile_count <= 500,
        "max_input_pixels": result.max_input_pixels,
        "max_tile_pixels": result.max_input_pixels,
        "largest_tile_pixels": result.max_input_pixels,
        "max_input_block": _rect_json(result.largest_source),
        "exact_match": result.exact_match,
        "tiles": tile_preview,
        "tiles_preview_only": result.tile_count > preview_limit,
        "tiles_preview_limit": preview_limit,
        "images": images,
    }


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.json.ensure_ascii = False

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/sample.png")
    def sample_png():
        if not SAMPLE_PATH.exists():
            return jsonify({"ok": False, "error": "sample image is missing"}), 404
        return send_file(SAMPLE_PATH, mimetype="image/png")

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            default_budget=DEFAULT_BUDGET,
            sample_exists=SAMPLE_PATH.exists(),
        )

    def _handle_form():
        budget_raw = _budget_from_form()
        use_sample = request.form.get("use_sample") in {"1", "true", "on", "是"}
        try:
            gray = _load_request_gray(use_sample)
            payload = _analyze_payload(gray, budget_raw, as_data_uri=True)
            return render_template(
                "index.html",
                default_budget=DEFAULT_BUDGET,
                sample_exists=SAMPLE_PATH.exists(),
                budget_value=budget_raw,
                result=payload,
                error=None,
            )
        except BudgetError as exc:
            return (
                render_template(
                    "index.html",
                    default_budget=DEFAULT_BUDGET,
                    sample_exists=SAMPLE_PATH.exists(),
                    budget_value=budget_raw,
                    result=None,
                    error=str(exc),
                ),
                422,
            )
        except (ValueError, FileNotFoundError) as exc:
            return (
                render_template(
                    "index.html",
                    default_budget=DEFAULT_BUDGET,
                    sample_exists=SAMPLE_PATH.exists(),
                    budget_value=budget_raw,
                    result=None,
                    error=str(exc),
                ),
                400,
            )
        except Exception:
            app.logger.exception("analysis failed")
            return (
                render_template(
                    "index.html",
                    default_budget=DEFAULT_BUDGET,
                    sample_exists=SAMPLE_PATH.exists(),
                    budget_value=budget_raw,
                    result=None,
                    error="图像无法处理，请确认上传的是有效的灰度图片。",
                ),
                400,
            )

    @app.post("/")
    def root_submit():
        return _handle_form()

    @app.post("/analyze")
    def analyze_form():
        return _handle_form()

    @app.post("/upload")
    def upload_form():
        return _handle_form()

    @app.post("/api/analyze")
    @app.post("/api/predict")
    @app.post("/predict")
    def api_analyze():
        budget_raw = (
            request.form.get("pixel_budget")
            or request.form.get("budget")
            or request.args.get("budget")
        )
        use_sample = request.form.get("use_sample") in {"1", "true", "on"}
        try:
            gray = _load_request_gray(use_sample)
            if budget_raw is None:
                budget_raw = str(DEFAULT_BUDGET)
            payload = _analyze_payload(gray, budget_raw, as_data_uri=False)
            return jsonify(payload)
        except BudgetError as exc:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": str(exc),
                        "budget": exc.budget,
                        "required_pixels": exc.required_pixels,
                        "required_shape": list(exc.required_shape)
                        if exc.required_shape
                        else None,
                    }
                ),
                422,
            )
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception:
            app.logger.exception("API analysis failed")
            return jsonify({"ok": False, "error": "image analysis failed"}), 400

    return app


app = create_app()
