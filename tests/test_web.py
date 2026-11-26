import io
from pathlib import Path

import numpy as np
from PIL import Image

from paper_qc.web import app

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "sample" / "black_spot_cross_tile.png"


def png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_and_index():
    client = app.test_client()
    assert client.get("/health").get_json() == {"status": "ok"}
    response = client.get("/")
    assert response.status_code == 200
    assert "造纸质检".encode() in response.data


def test_builtin_sample_exists_and_analyzes_with_four_crossing_tiles():
    assert SAMPLE.exists()
    client = app.test_client()
    response = client.post(
        "/analyze",
        data={"use_sample": "1", "pixel_budget": "1024"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    text = response.data.decode("utf-8")
    assert "逐像素一致性" in text
    assert "1008 / 1024" in text
    assert ">4<" in text  # tile count stat


def test_upload_api_returns_exact_match_and_png():
    rng = np.random.default_rng(7)
    image = np.full((41, 47), 245, dtype=np.uint8)
    image[18:25, 20:28] = 15
    image += rng.integers(0, 5, size=image.shape, dtype=np.uint8)

    response = app.test_client().post(
        "/api/analyze",
        data={
            "pixel_budget": "512",
            "image": (io.BytesIO(png_bytes(image)), "shot.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["ok"] is True
    assert payload["exact_match"] is True
    assert payload["max_input_pixels"] <= 512
    assert payload["images"]["mask_png_base64"]


def test_low_budget_html_shows_only_failure_reason_without_mask():
    response = app.test_client().post(
        "/analyze",
        data={"use_sample": "1", "pixel_budget": "16"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 422
    text = response.data.decode("utf-8")
    assert "预算不足" in text
    assert "25 像素" in text
    assert "data:image/png;base64" not in text


def test_low_budget_api_returns_422_and_requirement():
    response = app.test_client().post(
        "/api/analyze",
        data={"use_sample": "1", "pixel_budget": "24"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 422
    payload = response.get_json()
    assert payload["ok"] is False
    assert payload["required_pixels"] == 25
    assert "error" in payload


def test_missing_image_is_a_client_error():
    response = app.test_client().post(
        "/analyze",
        data={"pixel_budget": "1024"},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "请选择".encode() in response.data
