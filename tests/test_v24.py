"""Notebook 24 (amendment 11): the audit with more than three ladders."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMSHIFT_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import adaptive as AD  # noqa: E402
import config  # noqa: E402
import evidence as EV  # noqa: E402
import policies as PO  # noqa: E402


def test_levels_sum_to_delta_and_three_ladders_unchanged():
    assert EV.ladder_levels(3) == EV.LEVELS
    for L in (2, 3, 5, 10):
        lv = EV.ladder_levels(L)
        assert len(lv) == L and abs(sum(lv) - config.DELTA) < 1e-15
        assert all(lv[i] >= lv[i + 1] for i in range(L - 1))


def _toy(seed=0, n=300, G=5, H=12):
    rng = np.random.default_rng(seed)
    owner = rng.integers(0, H, size=n)                     # the record a task's context holds
    acts = rng.random(H) < 0.6
    base_y = np.stack([((owner < H - g) & acts[owner]).astype(int) for g in range(G)])
    base_s = (rng.random((G, n)) < 0.6).astype(int)
    base_h = [[[f"r{owner[q]}"] if base_y[g, q] else [] for q in range(n)] for g in range(G)]
    Hl = [f"r{i}" for i in range(H)]
    var = [[(q, 1 << owner[q], {1 << owner[q]: (0, int(base_s[g, q]), [])}) for q in range(n)] for g in range(G)]
    return EV.build_sequence(base_y, base_s, base_h, Hl, var)


def test_more_ladders_extend_the_three_ladder_audit():
    A = _toy()
    n = A.base_y.shape[1]
    lv3, lv6 = EV.ladder_levels(3), EV.ladder_levels(6)
    d3 = [PO.audit_draws(n, PO.n_k(0.05, x, 0), 50, 7 + j) for j, x in enumerate(lv3)]
    d6 = [PO.audit_draws(n, PO.n_k(0.05, x, 0), 50, 7 + j) for j, x in enumerate(lv6)]
    r3 = EV.chain_replay(A, None, d3, 0.05, 0, levels=lv3)
    r6 = EV.chain_replay(A, None, d6, 0.05, 0, levels=lv6)
    assert r6["entered"].max() <= 6 and r3["entered"].max() <= 3
    # every repair quarantines records that acted, so a deeper audit ends with at least as many caught records
    assert (r6["R_size"] >= 0).all() and r6["R_size"].mean() >= r3["R_size"].mean() - 1e-9
    s = EV.summary(r6, 0.05, 0.1)
    assert "beyond_ladder3_rate" in s and 0 <= s["beyond_ladder3_rate"] <= 1


def test_three_draws_reproduce_the_frozen_chain():
    A = _toy(1)
    n = A.base_y.shape[1]
    d = [PO.audit_draws(n, PO.n_k(0.05, x, 0), 40, 11 + j) for j, x in enumerate(EV.LEVELS)]
    a = EV.chain_replay(A, None, d, 0.05, 0)
    b = EV.chain_replay(A, None, d, 0.05, 0, levels=EV.ladder_levels(3))
    for key in ("ladder", "rung", "episodes", "R_size"):
        assert (a[key] == b[key]).all()


def test_judge24_names():
    import pandas as pd
    rr = pd.DataFrame([{"cell": "M1 honest", "alpha": 0.01, "k": 0, "method": AD.DEEP_NAME, "c3_p_value": 1.0, "certified_rate": 1.0, "utility_mean": 0.6}])
    br = pd.DataFrame([{"cell": "M1 honest", "alpha": 0.01, "method": "reuse all", "utility_mean": 0.5}])
    j = AD.judge24(rr, br, ["M1 honest"])
    assert j["C27"]["holds"] and j["C28"]["holds"] and j["C29"]["holds"]
    assert AD.CONFIRM10_USERS[0] == 370 and len(AD.CONFIRM10_USERS) == 30
