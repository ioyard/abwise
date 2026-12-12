"""The final `ablift` shim distribution must build and must not ship console scripts."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

SHIM = Path(__file__).resolve().parents[1] / "packaging" / "ablift-shim"


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_ablift_shim_builds_without_console_scripts(tmp_path):
    done = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path), str(SHIM)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    wheel = next(tmp_path.glob("ablift-*.whl"))
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        meta = next(zf.read(n).decode() for n in names if n.endswith("METADATA"))
    assert not any(n.endswith("entry_points.txt") for n in names)
    assert "Requires-Dist: abwise>=1.1.0" in meta
    assert "ablift/__init__.py" in names
