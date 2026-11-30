"""Test set-up: nothing is written outside the test's own temporary folders.

The library creates its output folder when it is imported, so PARAM_DECOMP_OUT_DIR and the writable root of
Stage 8 point to a fresh temporary folder before anything imports it.
"""
import os
import sys
import tempfile
from pathlib import Path

_SCRATCH = tempfile.mkdtemp(prefix="wdb8-tests-")
os.environ["WDB8_ROOT"] = os.path.join(_SCRATCH, "stage8")
os.environ["PARAM_DECOMP_OUT_DIR"] = os.path.join(_SCRATCH, "pd_out")
os.environ["WDBV_ROOT"] = os.path.join(_SCRATCH, "vpd-absent")
os.environ["WANDB_MODE"] = "disabled"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
