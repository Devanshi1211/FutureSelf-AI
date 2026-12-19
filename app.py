"""Unified entry point forwarding to backend.main:app.

The original stub app.py is preserved in _backup_original/app.py and FutureSelf-OLD/app.py.
Running either `uvicorn app:app` or `uvicorn backend.main:app` now starts the full
unified FutureSelf AI backend with all /api/* endpoints.
"""

from backend.main import app  # noqa: F401
