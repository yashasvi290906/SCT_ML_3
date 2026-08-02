"""Versioned API service facades.

These orchestration services sit between the API routers and the
inference / explainability engines.  No inference logic lives here.
"""

from __future__ import annotations

from pathlib import Path

from app.core.config import settings


def resolve_checkpoint_path() -> Path:
    """Resolve ``settings.MODEL_PATH`` to an absolute path.

    Relative values are resolved against the backend root (the directory
    containing the ``app`` package) so the service is independent of the
    process working directory.
    """
    path = Path(settings.MODEL_PATH)
    if path.is_absolute():
        return path
    backend_root = Path(__file__).resolve().parent.parent.parent.parent
    return backend_root / path
