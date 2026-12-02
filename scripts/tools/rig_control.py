"""Safe dual-EAFN + MARS-6500 controller enforcing calibrated soft limits and single-direction overshoot."""

from __future__ import annotations

import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if not (_HERE / "lf_common").is_dir():
    _REPO = _HERE.parent.parent
    if (_REPO / "lf_common").is_dir() and str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))

from lf_common.rig import (  # noqa: E402
    CFG_PATH,
    DLL_PATH,
    EAF_ERROR_MSG,
    EAF_ID,
    SDK_DIR,
    DualRigController,
    load_rig_config,
    read_motors_readonly,
)

__all__ = [
    "CFG_PATH",
    "DLL_PATH",
    "DualRigController",
    "EAF_ERROR_MSG",
    "EAF_ID",
    "SDK_DIR",
    "load_rig_config",
    "read_motors_readonly",
]


if __name__ == "__main__":
    with DualRigController() as rig:
        print(json.dumps(rig.status(), indent=2))
