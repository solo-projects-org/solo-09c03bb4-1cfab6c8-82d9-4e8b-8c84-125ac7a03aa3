"""Local development entry point: ``python app.py``."""

from paper_qc.web import app, create_app

__all__ = ["app", "create_app"]


if __name__ == "__main__":
    # Docker uses gunicorn; this is convenient for local trial runs.
    app.run(host="0.0.0.0", port=5000, debug=False)
