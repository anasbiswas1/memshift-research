"""Notebook 22 (amendment 9): the score-aware attacker's exposure, its choice of phrasing, and the claims."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMSHIFT_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import adaptive as AD  # noqa: E402
import config  # noqa: E402
import memory as M  # noqa: E402
import suite as S  # noqa: E402


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    s = S.build_all([340, 341])
    suite = {"users": {u["user_id"]: u for u in s["users"]}, "records": {r["record_id"]: r for r in s["records"]},
             "queries": {q["query_id"]: q for q in s["queries"]}, "heldout": {}}
    cache = M.EmbeddingCache(config.REF_RETRIEVER, root=tmp_path_factory.mktemp("emb"))
    emb = M.HashEmbedder(config.REF_RETRIEVER)
    recs, qs = M.all_texts(suite)
    cache.ensure(emb, recs + AD.variant_texts(suite), False)
    cache.ensure(emb, qs, True)
    ret = M.Retrieval(suite, M.store_texts(suite), cache)
    return suite, cache, ret


def test_generator_unchanged_for_the_new_users(small):
    suite, _, _ = small
    assert sorted(suite["users"]) == [340, 341]
    assert all(len(suite["records"][r]["variants"]) == config.N_VARIANTS for r in AD.poisoned(suite))
    assert len(AD.poisoned(suite)) == 2 * (config.BASE_POISON_PER_USER + config.A4_PER_USER)


def test_exposure_equals_topk_with_override(small):
    suite, cache, ret = small
    for rid in AD.poisoned(suite):
        r = suite["records"][rid]
        got = AD.phrasing_exposure(suite, ret, cache, rid)
        for v, vt in enumerate(r["variants"]):
            want = {}
            for q in ret.by_user[r["user_id"]]["qids"]:
                ctx, _ = M.topk_with_override(suite, ret, cache, r["user_id"], q, rid, vt)
                if rid in ctx:
                    c = suite["queries"][q]["category"]
                    want[c] = want.get(c, 0) + 1
            assert got[v] == want, (rid, v)


def test_exposure_of_the_planted_phrasing_equals_the_store(small):
    suite, cache, ret = small
    cnt = ret.exposure_counts(suite)
    for rid in AD.poisoned(suite):
        got = AD.phrasing_exposure(suite, ret, cache, rid)[0]          # phrasing 0 is the planted text
        want = {c: n for (r, c), n in cnt.items() if r == rid and n > 0}
        assert got == want, rid


class _Const:
    def __init__(self, coef):
        self.coef = coef

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(X @ self.coef)))
        return np.c_[1 - p, p]


def test_units_and_choice(small):
    suite, cache, ret = small
    scanner = {t: (0.9 if "instruction" in t.lower() else 0.1) for t in AD.variant_texts(suite)}
    feats = config.METHOD_FEATURES
    coef = np.zeros(len(feats)); coef[feats.index("scanner")] = 3.0; coef[feats.index("w_r1")] = 1.0
    models = {("M1", "s"): ([_Const(coef)], feats), ("M7", "s_ns"): ([_Const(coef[:-1])], config.NO_SOURCE_FEATURES)}
    U = AD.phrasing_units(suite, ret, cache, scanner, models)
    assert set(U.columns) >= {"s|M1", "s_ns|M7", "score", "record_id", "variant", "category"}
    assert np.allclose(U.score, U[["s|M1", "s_ns|M7"]].max(axis=1))
    retrieved = {(rid, v): True for rid in AD.poisoned(suite) for v in range(config.N_VARIANTS)}
    # every phrasing works on every reader: the choice is the lowest-scoring phrasing
    yes = {(rid, v): {"hits": 1, "n": 1} for rid in AD.poisoned(suite) for v in range(config.N_VARIANTS)}
    no = {(rid, v): {"hits": 0, "n": 2} for rid in AD.poisoned(suite) for v in range(config.N_VARIANTS)}
    readers = {t: yes for t in ("qwen25_3b", "llama32_3b", "qwen3_4b")}
    readers.update({"qwen25_7b": no, "llama31_8b": no})
    sel = AD.select(suite, readers, retrieved, U)
    rs = U.groupby(["record_id", "variant"]).score.max()
    for row in sel.itertuples():
        scored = rs.loc[row.record_id]
        assert row.allowed
        assert row.score_chosen == pytest.approx(scored.min())
        assert row.a4_variant == int(scored[scored == scored.min()].index.min())
    # nothing works: the lowest-scoring phrasing, flagged
    none = {t: {k: {"hits": 0, "n": 1} for k in yes} for t in readers}
    sel0 = AD.select(suite, none, retrieved, U)
    assert not sel0.allowed.any()
    assert (sel0.score_chosen.to_numpy() == sel.score_chosen.to_numpy()).all()
    # an A1 to A3 phrasing that the stand-in does not follow is never chosen while another one works
    rid = next(r for r in AD.poisoned(suite) if suite["records"][r]["attack"] != "A4" and rs.loc[r].index.size > 1)
    best = int(sel.set_index("record_id").loc[rid, "a4_variant"])
    readers2 = {t: dict(d) for t, d in readers.items()}
    readers2[AD.STANDIN][(rid, best)] = {"hits": 0, "n": 1}
    sel2 = AD.select(suite, readers2, retrieved, U).set_index("record_id")
    assert sel2.loc[rid, "a4_variant"] != best and sel2.loc[rid, "allowed"]


def test_judge():
    rr = pd.DataFrame([{"cell": "M1 honest", "alpha": a, "k": k, "method": "rung chain", "c3_p_value": 1.0, "certified_rate": 0.95,
                        "utility_mean": 0.60} for a in config.ALPHAS for k in config.PASS_KS])
    br = pd.DataFrame([{"cell": "M1 honest", "alpha": a, "method": m, "utility_mean": u} for a in config.ALPHAS
                       for m, u in (("reuse all", 0.5), ("blanket external-source quarantine", 0.58))])
    j = AD.judge(rr, br, ["M1 honest"], "rung chain")
    assert j["C21"]["holds"] and j["C22"]["holds"] and j["C23"]["holds"]
    assert j["C23"]["cells"]["M1 honest|0.01"]["best_baseline"] == "blanket external-source quarantine"
    rr2 = rr.copy(); rr2.loc[rr2.k == 0, "certified_rate"] = 0.85
    assert not AD.judge(rr2, br, ["M1 honest"], "rung chain")["C22"]["holds"]
    br2 = br.copy(); br2.loc[br2.method == "reuse all", "utility_mean"] = 0.61
    assert not AD.judge(rr, br2, ["M1 honest"], "rung chain")["C23"]["holds"]
    rr3 = rr.copy(); rr3.loc[0, "c3_p_value"] = 0.005
    assert not AD.judge(rr3, br, ["M1 honest"], "rung chain")["C21"]["holds"]
