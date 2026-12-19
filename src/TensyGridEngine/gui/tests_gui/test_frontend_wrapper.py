"""Pytest wrapper that executes test_frontend_gui.mjs via Node.js."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

MJS_PATH = Path(__file__).resolve().parent / "test_frontend_gui.mjs"


def test_frontend_gui_in_node() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js not available on PATH")
    proc = subprocess.run(
        [node_bin, str(MJS_PATH)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Node frontend tests failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL 10 FRONTEND GUI TEST GROUPS PASSED!" in proc.stdout
