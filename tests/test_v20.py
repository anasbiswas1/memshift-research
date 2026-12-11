"""Notebook 20: the deployed records, the audit tokens, and the rebuild of notebook 19's cells from its reports."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMSHIFT_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import evidence as EV  # noqa: E402
import policies as PO  # noqa: E402


def _random_sequence(rng, G=5, n=300, H=4):
    base_y = (rng.random((G, n)) < np.linspace(0.0, 0.02, G)[:, None]).astype(int)
    base_s = (rng.random((G, n)) < 0.5).astype(int)
    hits = [[[f"r{rng.integers(H)}"] if y else [] for y in row] for row in base_y]
    names = [f"r{i}" for i in range(H)]
    var = []
    for g in range(G):
        lst = []
        for qi in rng.choice(n, size=20, replace=False):
            held = sorted(rng.choice(H, size=rng.integers(1, 3), replace=False))
            mask = sum(1 << int(i) for i in held)
            table = {}
            for sub in range(1, mask + 1):
                if sub & ~mask:
                    continue
                table[sub] = (int(rng.random() < 0.01), int(rng.random() < 0.5), [])
            lst.append((int(qi), mask, table))
        var.append(lst)
    return EV.build_sequence(base_y, base_s, hits, names, var), names


def test_tokens_count_the_audit_episodes():
    rng = np.random.default_rng(1)
    A, H = _random_sequence(rng)
    ones = EV.token_sequence(np.ones(A.base_y.shape, int), [[(qi, m, {sub: 1 for sub in t}) for qi, m, t in lst] for lst in A.var])
    n = A.base_y.shape[1]
    draws = tuple(PO.audit_draws(n, PO.n0(0.02, lv), 200, 7 + j) for j, lv in enumerate(EV.LEVELS))
    rep = EV.chain_replay(A, None, draws, 0.02, cost=(ones, ones))
    assert np.array_equal(rep["tokens"], rep["episodes"].astype(float))
    plain = EV.chain_replay(A, None, draws, 0.02)
    for key in ("ladder", "rung", "episodes", "r", "R_size"):
        assert np.array_equal(plain[key], rep[key])


def test_deployed_on_the_same_population_gives_the_replayed_rate():
    rng = np.random.default_rng(2)
    A, H = _random_sequence(rng)
    n = A.base_y.shape[1]
    draws = tuple(PO.audit_draws(n, PO.n0(0.01, lv), 300, 11 + j) for j, lv in enumerate(EV.LEVELS))
    rep = EV.chain_replay(A, None, draws, 0.01)
    r, s = EV.deployed_on(rep, A, None, 0.0, 0.123)
    ok = rep["ladder"] > 0
    assert np.allclose(r[ok], rep["r"][ok]) and np.allclose(s[ok], rep["success"][ok])
    assert np.all(s[~ok] == 0.123)


@pytest.mark.skipif(not (config.REPORTS / "19_claims.json").exists(), reason="notebook 19 not run")
def test_the_cells_of_notebook_19_rebuild_exactly():
    claims = json.loads((config.REPORTS / "19_claims.json").read_text())
    cand = pd.read_csv(config.REPORTS / "19_candidate_outcomes.csv.gz")
    rep = pd.read_csv(config.REPORTS / "19_repair_outcomes.csv.gz")
    rr = pd.read_csv(config.REPORTS / "19_rung_replay.csv")
    for cell in ("dev M1", "dev M7", "dev M7 transferred", "conf M7"):
        info = claims["cells"][cell]
        mig = info["migration"]
        c = cand[cand.cell == cell]
        names = [n for n in c.name.unique() if n != "reset"]
        A_names = [n for n in names if "without the provenance label" not in n]
        B_names = [n for n in names if "without the provenance label" in n] if info["label_free_reachable"] else None
        A, B, qids, _ = EV.sequences_from_reports(c, rep[rep.cell == cell], info["H"], A_names, B_names)
        assert [int(x) for x in A.base_y.sum(axis=1)] == info["attacked_by_rung"]
        for k in (0, 2):
            for al in config.ALPHAS:
                draws = EV.nb19_draws(cell, mig, al, k, len(qids))
                for later, meth in ((True, EV.NAME), (False, config.CHAIN_NAME)):
                    got = EV.summary(EV.chain_replay(A, B, draws, al, k, later_rungs=later), al, info["reset_success"])
                    want = rr[(rr.cell == cell) & (rr.alpha == al) & (rr.k == k) & (rr.method == meth)].iloc[0]
                    assert abs(got["utility_mean"] - want.utility_mean) < 1e-12, (cell, k, al, meth)
                    assert abs(got["audit_executions_mean"] - want.audit_executions_mean) < 1e-9
