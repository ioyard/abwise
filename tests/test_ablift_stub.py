"""The ablift 1.0.1 stub builds, has no dependencies, and its command only points to abwise."""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

STUB = Path(__file__).resolve().parents[1] / "packaging" / "ablift-stub"


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_stub_wheel_installs_a_command_that_points_to_abwise(tmp_path):
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(tmp_path), str(STUB)], check=True)
    (wheel,) = tmp_path.glob("ablift-1.0.1-*.whl")
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        metadata = zf.read(next(n for n in names if n.endswith("METADATA"))).decode()
    assert "Requires-Dist" not in metadata
    assert not any(
        n.startswith("ablift/") and n.endswith(".py") and "__init__" not in n for n in names
    )

    venv = tmp_path / "venv"
    subprocess.run(["uv", "venv", "-q", str(venv)], check=True)
    py = venv / "bin" / "python"
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(py), str(wheel)], check=True)
    run = subprocess.run([str(venv / "bin" / "ablift"), "analyze"], capture_output=True, text=True)
    assert run.returncode == 1
    assert run.stdout == ""
    assert "uv tool install abwise" in run.stderr
