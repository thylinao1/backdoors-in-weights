"""Stage 11 (`protocols/stage11-vpd-cross-evaluations.md`, version 1.0): where the Stage 8 environment's Stage 11 scripts
find the repository's scripts folder (the registry `stage11_conditions.py`, `rules.py`, `summarise_stage8_w3.py`) and the
Stage 8 package `wdb8`.

Two layouts exist: the repository itself (this folder is <repo>/stage8/scripts), and the Stage 8 deployment on the
cluster (~/wdb/stage8/scripts, deployed by stage8/cluster/deploy.sh beside the repository's ~/wdb/repo). WDB_REPO names
the repository folder (cluster/stage11_vpd.sbatch sets it); without it the repository is the folder two levels up. If the
registry is not found there, the import fails with the folder it looked in.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def repo_root() -> Path:
    named = os.environ.get("WDB_REPO")
    root = Path(named) if named else HERE.parents[1]
    if not (root / "scripts" / "stage11_conditions.py").is_file():
        raise ImportError(f"no scripts/stage11_conditions.py under {root}: set WDB_REPO to the repository folder")
    return root


def use_repo() -> Path:
    """Put the repository's scripts folder and the Stage 8 package on sys.path; returns the repository folder."""
    root = repo_root()
    for folder in (HERE.parent / "src", root / "scripts", HERE):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return root
