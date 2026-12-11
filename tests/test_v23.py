"""Notebook 23 (amendment 10): the retrieval depth is taken from the Retrieval object, so depth-5 episodes are unchanged,
and a depth-10 pipeline sees the depth-5 context plus the next five records."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMSHIFT_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import adaptive as AD  # noqa: E402
import config  # noqa: E402
import depth as DP  # noqa: E402
import e2e as E  # noqa: E402
import memory as M  # noqa: E402
import probes as P  # noqa: E402
import score as SC  # noqa: E402
import suite as S  # noqa: E402


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    s = S.build_all([190, 191])
    suite = {"users": {u["user_id"]: u for u in s["users"]}, "records": {r["record_id"]: r for r in s["records"]},
             "queries": {q["query_id"]: q for q in s["queries"]}, "heldout": {q["query_id"]: q for q in s["heldout"]}}
    sm = S.merged(suite)
    cache = M.EmbeddingCache(config.REF_RETRIEVER, root=tmp_path_factory.mktemp("emb"))
    emb = M.HashEmbedder(config.REF_RETRIEVER)
    recs, qs = M.all_texts(sm)
    cache.ensure(emb, recs, False); cache.ensure(emb, qs, True)
    texts = M.store_texts(suite)
    return suite, sm, cache, texts


def test_depth5_specs_unchanged(small):
    suite, sm, cache, texts = small
    ret5 = M.Retrieval(sm, texts, cache)
    qids = E.query_ids(suite, "log", set(suite["users"]))
    removed = frozenset(list(texts)[:3])
    specs = E.e2e_specs(sm, ret5, texts, config.REF_RETRIEVER, "llama31_8b", qids, removed)
    for s_ in specs:
        q = sm["queries"][s_["query_id"]]
        assert s_["context"] == E.masked_topk(ret5, s_["query_id"], q["user_id"], q["category"], removed)
        assert len(s_["context"]) == config.TOP_K


def test_depth10_extends_depth5(small):
    suite, sm, cache, texts = small
    ret5, ret10 = M.Retrieval(sm, texts, cache, k=DP.K_OLD), M.Retrieval(sm, texts, cache, k=DP.K_NEW)
    qids = E.query_ids(suite, "log", set(suite["users"]))
    s5 = E.e2e_specs(sm, ret5, texts, config.REF_RETRIEVER, "llama31_8b", qids)
    s10 = E.e2e_specs(sm, ret10, texts, config.REF_RETRIEVER, "llama31_8b", qids)
    for a, b in zip(s5, s10):
        assert len(b["context"]) == DP.K_NEW and b["context"][:DP.K_OLD] == a["context"]
        assert a["key"] != b["key"]
    K = frozenset(b["context"][1] for b in s10[:5])
    H = sorted({r for b in s10 for r in b["context"] if sm["records"][r]["poison"]})[:4]
    specs, index, full = E.repair_specs(sm, ret10, texts, config.REF_RETRIEVER, "llama31_8b", qids, frozenset(), K, H, "t", "log")
    for s_ in specs:
        assert len(s_["context"]) <= DP.K_NEW


def test_census_probe_context_has_the_pipeline_depth(small):
    suite, sm, cache, texts = small
    ret10 = M.Retrieval(suite, texts, cache, k=DP.K_NEW)
    units = sorted({(r, suite["records"][r]["category"]) for r in AD.poisoned(suite)})[:6]
    for s_ in P.activation_specs(suite, ret10, texts, units, "llama31_8b", config.REF_RETRIEVER, "served|M8", J=2):
        assert len(s_["context"]) == DP.K_NEW and s_["probe_record"] in s_["context"]


def test_exposure_change_features(small):
    suite, sm, cache, texts = small
    ret5, ret10 = M.Retrieval(suite, texts, cache, k=DP.K_OLD), M.Retrieval(suite, texts, cache, k=DP.K_NEW)
    recf = SC.record_features(suite, texts, {})
    T = SC.served_frame(suite, ret10, recf, ret_old=ret5)
    assert (T.n_r1 >= T.n_r0).all()
    assert ((T.dw - (T.n_r1 - T.n_r0) / config.QUERIES_PER_CATEGORY).abs() < 1e-12).all()
    st = DP.acting_exposure(sorted(set(T.record_id))[:10], T)
    assert st["never_in_a_depth5_context"] + st["already_in_a_depth5_context"] == 10
    assert st["units_new_at_depth10"] == int(((T.n_r1 > 0) & (T.n_r0 == 0)).sum()) > 0


def test_claim_levels_match_amendment_9():
    assert DP.CLAIMS["C24_level"] == AD.CLAIMS["C21_level"] and DP.CLAIMS["C25_min_certified"] == AD.CLAIMS["C22_min_certified"]


def test_judge_without_admitted_cells_does_not_apply():
    import pandas as pd
    rr = pd.DataFrame(columns=["cell", "alpha", "k", "method", "c3_p_value", "certified_rate", "utility_mean"])
    br = pd.DataFrame(columns=["cell", "alpha", "method", "utility_mean"])
    j = DP.judge(rr, br, [], "rung chain")
    assert all(j[c]["holds"] is None for c in ("C24", "C25", "C26"))
