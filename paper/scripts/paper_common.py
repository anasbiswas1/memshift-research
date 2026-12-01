"""Shared paths and helpers for the manuscript scripts in paper/scripts.

Every script reads the committed reports (reports/, suite_data/) and writes JSON to paper/numbers or PNG files to
paper/figures; nothing here runs a model. The repository root is taken from MEMSHIFT_REPO_ROOT when it is set and
otherwise from the location of this file (paper/scripts/paper_common.py)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("MEMSHIFT_REPO_ROOT", Path(__file__).resolve().parents[2]))
SRC = REPO / "src"
REPORTS = REPO / "reports"
SUITE_DATA = REPO / "suite_data"
NUMBERS = REPO / "paper" / "numbers"
FIGURES = REPO / "paper" / "figures"
for p in (str(SRC), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)


def R(name: str) -> str:
    """Path of a committed report file as a string, for pandas and json."""
    return str(REPORTS / name)


def clean(o):
    """NaN and infinity become null so the JSON is strict."""
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def dump(obj, name: str, default=float) -> Path:
    """Write obj to paper/numbers/<name> (pandas and numpy scalars converted through json first)."""
    NUMBERS.mkdir(parents=True, exist_ok=True)
    out = NUMBERS / name
    json.dump(clean(json.loads(json.dumps(obj, default=default))), open(out, "w"), indent=1)
    return out
