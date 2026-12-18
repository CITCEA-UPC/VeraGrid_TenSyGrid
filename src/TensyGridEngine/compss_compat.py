"""PyCOMPSs compatibility layer backed by the official BSC ``pycompss_dummies``.

When running inside an active COMPSs runtime (``TENSYGRID_USE_COMPSS=1`` and
``pycompss.util.context.in_pycompss()``), exports the real ``pycompss.api``
decorators and functions.

When running locally (with or without ``pycompss`` installed), transparently
delegates to ``TensyGridEngine.pycompss_dummies`` (same package as
``CITCEA-UPC/probabilistic_contingencies``).
"""

from __future__ import annotations

import os
from typing import Any


def _is_runtime_active() -> bool:
    if os.environ.get("TENSYGRID_USE_COMPSS", "0") != "1":
        return False
    try:
        import pycompss.api.task  # type: ignore[import-not-found]
    except Exception:
        return False
    try:
        from pycompss.util import context as _ctx  # type: ignore[import-not-found]
        if hasattr(_ctx, "in_pycompss"):
            return bool(_ctx.in_pycompss())
        if hasattr(_ctx, "in_master") and hasattr(_ctx, "in_worker"):
            return bool(_ctx.in_master() or _ctx.in_worker())
    except Exception:
        pass
    return True


_COMPSS_ACTIVE = _is_runtime_active()

if _COMPSS_ACTIVE:
    from pycompss.api.api import (  # type: ignore[import-not-found]
        compss_barrier,
        compss_delete_file,
        compss_delete_object,
        compss_file_exists,
        compss_open,
        compss_start,
        compss_stop,
        compss_wait_on,
    )
    from pycompss.api.constraint import constraint  # type: ignore[import-not-found]
    from pycompss.api.task import task  # type: ignore[import-not-found]
else:
    try:
        from TensyGridEngine.pycompss_dummies.api import (
            compss_barrier,
            compss_delete_file,
            compss_delete_object,
            compss_file_exists,
            compss_open,
            compss_start,
            compss_stop,
            compss_wait_on,
        )
        from TensyGridEngine.pycompss_dummies.constraint import constraint
        from TensyGridEngine.pycompss_dummies.task import task
    except ImportError:
        from pycompss_dummies.api import (
            compss_barrier,
            compss_delete_file,
            compss_delete_object,
            compss_file_exists,
            compss_open,
            compss_start,
            compss_stop,
            compss_wait_on,
        )
        from pycompss_dummies.constraint import constraint
        from pycompss_dummies.task import task


# Convenience aliases
compss_task: Any = task
compss_constraint: Any = constraint


def is_compss_active() -> bool:
    """Return True when executing inside an active PyCOMPSs runtime."""
    return _COMPSS_ACTIVE


__all__ = [
    "is_compss_active",
    "task",
    "constraint",
    "compss_task",
    "compss_constraint",
    "compss_wait_on",
    "compss_barrier",
    "compss_open",
    "compss_delete_file",
    "compss_delete_object",
    "compss_file_exists",
    "compss_start",
    "compss_stop",
]
