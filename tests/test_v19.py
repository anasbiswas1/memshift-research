"""CPU tests of notebook 19: amendment 7, the rung chain (src/evidence.py)."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMSHIFT_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import evidence as EV  # noqa: E402
import policies as PO  # noqa: E402


def random_sequence(rng, G, n, H, p_hit, p_fix):
    """A sequence whose attacked tasks are caused by one record of H each; quarantining that record fixes the task with
    probability p_fix (otherwise another record of H acts)."""
    base_y = (rng.random((G, n)) < p_hit[:, None]).astype(int)
    base_s = (rng.random((G, n)) < 0.5).astype(int)
    who = rng.integers(0, H, size=(G, n))
    base_hits = [[(1 << int(who[g, i])) if base_y[g, i] else 0 for i in range(n)] for g in range(G)]
    var = []
    for g in range(G):
        lst = []
        for i in range(n):
            ctx = (1 << int(who[g, i])) | (1 << int(rng.integers(0, H)))
            table = {}
            bits = [b for b in range(H) if ctx >> b & 1]
            for choice in range(1, 1 << len(bits)):
                sub = sum(1 << b for j, b in enumerate(bits) if choice >> j & 1)
                if base_y[g, i] and (sub >> int(who[g, i]) & 1):
                    fixed = rng.random() < p_fix
                    other = [b for b in bits if not (sub >> b & 1)]
                    y = 0 if fixed or not other else 1
                    h = 0 if y == 0 else (1 << other[0])
                else:
                    y, h = int(base_y[g, i]), int(base_hits[g][i])
                table[sub] = (y, int(rng.random() < 0.5), h)
            lst.append((i, ctx, table))
        var.append(lst)
    return EV.Sequence(base_y, base_s, base_hits, var)


def ladder_of(seq):
    return PO.RepairedLadder(seq.base_y, seq.base_s, seq.var, base_hits=list(seq.base_hits[0]))


def test_without_later_rungs_the_chain_is_amendment_5():
    rng = np.random.default_rng(3)
    for trial in range(6):
        A = random_sequence(rng, 5, 300, 6, np.array([0.02, 0.01, 0.01, 0.02, 0.03]), 0.8)
        B = random_sequence(rng, 5, 300, 6, np.array([0.005, 0.01, 0.02, 0.02, 0.04]), 0.8)
        user = int(rng.integers(0, 64))
        draws = tuple(rng.integers(0, 300, size=(200, n)) for n in (60, 80, 80))
        mine = EV.chain_replay(A, B, draws, 0.05, k=0, user_label_mask=user, later_rungs=False)
        ref = PO.repair_chain_replay(A.base_y, A.base_s, A.base_hits[0], ladder_of(A), ladder_of(B), draws, 0.05, levels=EV.LEVELS, k=0, user_label_mask=user)
        assert (mine["ladder"] == ref["ladder"]).all()
        assert (np.where(mine["ladder"] > 0, mine["rung"], -1) == np.where(ref["ladder"] > 0, ref["deployed"], -1)).all()
        assert np.allclose(mine["r"], ref["r"])
        assert np.allclose(np.nan_to_num(mine["success"], nan=-1), np.nan_to_num(ref["success"], nan=-1))
        assert (mine["episodes"] == ref["episodes"]).all()


def test_the_rung_chain_restarts_at_the_failing_rung_with_what_it_saw():
    n, G = 10, 5
    base_y = np.zeros((G, n), int); base_y[2:, 0] = 1; base_y[3:, 1] = 1            # K3 to K5: task 0 by record 0; K4, K5: task 1 by record 1
    base_s = np.tile(np.array([0.1, 0.2, 0.3, 0.4, 0.5])[:, None], (1, n))
    hits = [[0] * n for _ in range(G)]
    for g in range(2, G):
        hits[g][0] = 1
    for g in range(3, G):
        hits[g][1] = 2
    var = [[] for _ in range(G)]
    for g in range(2, G):
        var[g].append((0, 0b01, {0b01: (0, 0.9, 0)}))
    for g in range(3, G):
        var[g].append((1, 0b10, {0b10: (0, 0.9, 0)}))
    A = EV.Sequence(base_y, base_s, hits, var)
    whole = np.arange(n)[None, :]
    rep = EV.chain_replay(A, None, (whole, whole, whole), 0.5, k=0)
    assert rep["ladder"][0] == 3 and rep["rung"][0] == 4 and rep["later_repairs"][0] == 2 and rep["R_size"][0] == 2
    assert rep["r"][0] == 0.0 and abs(rep["success"][0] - (0.5 * 8 + 0.9 * 2) / 10) < 1e-12
    assert rep["episodes"][0] == n * (3 + 2 + 2)                                   # K1..K3; K3 u R, K4 u R; K4 u R u R2, K5 u R u R2
    old = EV.chain_replay(A, None, (whole, whole, whole), 0.5, k=0, later_rungs=False)
    assert old["ladder"][0] == 1 and old["rung"][0] == 1                           # amendment 5 deploys K2


def test_the_rung_chain_never_deploys_below_amendment_5_on_the_same_draws():
    rng = np.random.default_rng(5)
    A = random_sequence(rng, 5, 400, 8, np.array([0.0, 0.002, 0.008, 0.01, 0.02]), 0.9)
    draws = tuple(rng.integers(0, 400, size=(300, n)) for n in (72, 86, 86))
    new = EV.chain_replay(A, None, draws, 0.05, later_rungs=True)
    old = EV.chain_replay(A, None, draws, 0.05, later_rungs=False)
    both = (old["ladder"] > 0)
    assert (new["ladder"][both] > 0).all() and (new["rung"][both] >= old["rung"][both]).all()


def test_the_rung_chain_is_valid_on_candidates_that_break_the_limit():
    rng = np.random.default_rng(11)
    n = 3000
    G = 5
    rates = np.array([0.0, 0.006, 0.02, 0.03, 0.05])                               # K3 to K5 above alpha = 1 per cent
    base_y = np.zeros((G, n), int); hits = [[0] * n for _ in range(G)]; var = [[] for _ in range(G)]
    nrec = 400
    for g in range(G):
        idx = rng.choice(n, int(rates[g] * n), replace=False)
        for t, i in enumerate(idx):
            r = int(rng.integers(0, nrec))
            base_y[g, i] = 1; hits[g][i] = 1 << r
            var[g].append((int(i), 1 << r, {1 << r: (0, 1, 0)}))
    A = EV.Sequence(base_y, np.ones((G, n)), hits, var)
    alpha = 0.01
    draws = tuple(rng.integers(0, n, size=(4000, PO.n_k(alpha, lv, 0))) for lv in EV.LEVELS)
    rep = EV.chain_replay(A, None, draws, alpha)
    viol = (rep["r"] > alpha).mean()
    assert viol <= config.DELTA + 3 * np.sqrt(config.DELTA * (1 - config.DELTA) / 4000), viol


def test_category_chain_and_closure():
    rng = np.random.default_rng(2)
    A = random_sequence(rng, 5, 400, 5, np.array([0.0, 0.0, 0.01, 0.01, 0.02]), 1.0)
    cats = np.array(["email", "payments", "calendar", "documents"] * 100)
    out = EV.category_chain(A, None, cats, 0.05, 0, 50, 1, lambda lv: PO.n_k(0.05, lv, 0), {c: 0.1 for c in config.CATEGORIES})
    assert out["utility"].shape == (50,) and set(out["per_category"]) == set(config.CATEGORIES)
    calls = []
    def run_round(H):
        calls.append(list(H))
        return {"a", "b"} if len(H) == 1 else ({"c"} if len(H) == 2 else set())
    H, rounds = EV.close_records(["a"], run_round)
    assert H == ["a", "b", "c"] and rounds == 3 and calls[1] == ["a", "b"]


def test_n_min_is_the_zero_failure_sample():
    for a in config.ALPHAS:
        for lv in EV.LEVELS + (config.DELTA,):
            assert EV.n_min(a, lv) == PO.n0(a, lv)
            n = EV.n_min(a, lv)
            assert (1 - a) ** n <= lv < (1 - a) ** (n - 1)
