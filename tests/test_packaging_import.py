"""Packaging and out-of-repo wheel import verification tests."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_wheel_build_and_out_of_repo_import(tmp_path: pathlib.Path):
    src_copy = tmp_path / "pkg_src"
    src_copy.mkdir()
    shutil.copy2(REPO_ROOT / "pyproject.toml", src_copy / "pyproject.toml")
    for pkg in ("lf_common", "algorithms", "configs", "pipelines"):
        shutil.copytree(
            REPO_ROOT / pkg,
            src_copy / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    work_cwd = tmp_path / "outside"
    work_cwd.mkdir()

    build = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(wheel_dir),
            str(src_copy),
        ],
        cwd=str(work_cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, f"pip wheel failed:\n{build.stdout}\n{build.stderr}"
    wheels = list(wheel_dir.glob("lf_calibration-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, got {wheels}"

    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
        assert "lf_common/__init__.py" in names
        assert "lf_common/circle_target.py" in names
        assert "lf_common/static/viewer_common.css" in names
        assert "lf_common/static/viewer_common.js" in names
        assert "configs/rig_devices.p16gen2.snapshot.json" in names
        assert "configs/sample_lists/20251031_real1_lambertian_strict.txt" in names
        assert "configs/sample_lists/20251031_real2_lambertian_strict.txt" in names
        assert "configs/sample_lists/20251222_real1_lambertian_strict.txt" in names
        assert "algorithms/preprocess/__init__.py" in names
        zf.extractall(site_dir)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(site_dir)
    env["PYTHONUTF8"] = "1"
    # Verify running from out-of-repo cwd with site_dir ONLY (no repo root in sys.path)
    check_code = f"""
import importlib.resources
import pathlib
import sys

repo_root = pathlib.Path({repr(str(REPO_ROOT))}).resolve()
assert all(pathlib.Path(p or ".").resolve() != repo_root for p in sys.path)

import lf_common
assert "gxipy" not in sys.modules
assert "numpy" not in sys.modules
assert "cv2" not in sys.modules

css = importlib.resources.files("lf_common").joinpath("static", "viewer_common.css").read_text(encoding="utf-8")
js = importlib.resources.files("lf_common").joinpath("static", "viewer_common.js").read_text(encoding="utf-8")
assert "--bg:" in css
assert "LFViewerCommon" in js

import lf_common.io
import lf_common.rig
import lf_common.camera
import lf_common.viewer
import lf_common.circle_target
assert "gxipy" not in sys.modules
assert hasattr(lf_common.circle_target, "TargetMeter")

cfg = lf_common.rig.load_rig_config(allow_snapshot=True)
assert cfg["motors"]["zoom"]["sn"] == "60008053e069f0dc"

import algorithms.preprocess
import configs.contracts
import configs.dataset_20251222
import pipelines

rel_sample = pathlib.PureWindowsPath(configs.dataset_20251222.CONFIG["photometric_refine"]["sample_lists"]["real1"])
assert rel_sample.parts[0] == "configs"
sample_txt = importlib.resources.files("configs").joinpath(*rel_sample.parts[1:]).read_text(encoding="utf-8")
assert len(sample_txt.strip().splitlines()) > 0
"""
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=str(work_cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Out-of-repo wheel import failed:\n{proc.stdout}\n{proc.stderr}"
