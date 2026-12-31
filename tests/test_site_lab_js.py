# -*- coding: utf-8 -*-
"""Run the Fase 3D pure-logic JS tests (node) from pytest; skip only if node is missing."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEST_JS = ROOT / "tests" / "site_lab_logic.test.mjs"


def test_site_lab_logic_js_suite():
    node = shutil.which("node")
    if not node:
        pytest.skip("node non disponibile su questo host")
    r = subprocess.run([node, str(TEST_JS)], capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
    assert r.returncode == 0, (r.stdout[-2000:] + "\n" + r.stderr[-2000:])
    assert "tests passed" in r.stdout
