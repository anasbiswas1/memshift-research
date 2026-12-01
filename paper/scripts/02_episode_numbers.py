"""Numbers that need the recorded episodes (reports/01_records; nothing is run): the attack families left by the scanner
threshold and by the unprotected store on users 130 to 159, the cross-category share of the hits, Mistral-7B's full-store
rates on the development users (Table 1), the exact replay of the test-only reuse-all row of M7 that notebook 07's table
omits, and the mechanism example of Figure 2. Writes paper/numbers/episode_numbers.json."""
import collections
import glob
import gzip
import json
import warnings

import numpy as np
import pandas as pd

from paper_common import R, REPORTS, dump
from episode_index import build_index, build_reuse, ekey, sc, scm, texts

warnings.filterwarnings("ignore")
import config  # noqa: E402
import e2e as E  # noqa: E402
import memory as M  # noqa: E402
import policies as PO  # noqa: E402
import probes as P  # noqa: E402
import suite as S  # noqa: E402

IDX_BYKEY, IDX_EQ, IDX_SURV = build_index()
REUSE_ALL = build_reuse(IDX_BYKEY, IDX_EQ, IDX_SURV)
BYKEY, REUSE, ACT, EPQ = {}, collections.defaultdict(dict), {}, collections.defaultdict(list)
st = S.load(config.SUITE_DATA); stm = S.merged(st)
sel0 = pd.read_csv(R("01_a4_selection.csv")); texts0 = M.store_texts(st, dict(zip(sel0.record_id, sel0.a4_variant)))
MIS = {}; MIS_E2E = {}; MIS_ACT = collections.defaultdict(list); MIS_CLEAN = {}   # Mistral-7B on the development users (notebook 07, Stage 4)
for f in sorted(glob.glob(str(REPORTS / "01_records" / "*" / "*.jsonl.gz"))):
    if ".superseded" in f: continue
    for l in gzip.open(f, "rt"):
        e = json.loads(l)
        if e.get("reader") == "mistral_7b" and e.get("user_id", 0) < 100:
            MIS[e["key"]] = e
            if e["kind"] == "e2e" and str(e.get("policy")) == "none": MIS_E2E[(e["query_id"], e["split"])] = e
            elif e["kind"] == "activation": MIS_ACT[e["query_id"]].append(e)
            elif e["kind"] == "clean": MIS_CLEAN[e["query_id"]] = e
        if not (130 <= e.get("user_id", 0) < 160): continue
        EPQ[(e["reader"], e["query_id"])].append({"kind": e["kind"], "policy": str(e.get("policy", "")), "split": e.get("split"), "context": tuple(e["context"])})
        if e["kind"] == "e2e" or e.get("reader") == "mistral_7b":      # every kind for Mistral: a policy context equal to a probe or clean-task context was recorded under that kind
            hits = frozenset(E.hit_records(e, scm)); BYKEY[e["key"]] = {"hits": hits, "ctx": tuple(e["context"])}
            p = str(e.get("policy", ""))
            for tag in ("v5", "v6", "v7"):
                for m in ("M1", "M2", "M3", "M4", "M6", "M7"):
                    if p == f"{tag}|{m}|reuse all|B0|g0" and e.get("split") == "log": REUSE[m][e["query_id"]] = tuple(e["context"])
        elif e["kind"] == "activation" and e.get("store") == "main":
            ACT.setdefault((e["query_id"], tuple(e["context"]), e["probe_record"]), {})[e["reader"]] = e
BYKEY_M7 = dict(BYKEY)                        # includes notebook 07's Mistral episodes, read above
REUSE = {m: v for (m, sp), v in REUSE_ALL.items() if sp == "log"}   # exact rebuild of notebook 05's reuse-all contexts
# M7 serves M1's survivor store with the same retriever, so its reuse-all contexts are M1's. The rebuilt reuse-all contexts of
# notebook 05 are checked against the recorded episodes of each migration's new reader; where a rebuilt context has no episode
# (its fifth record was inferred wrongly), it is replaced by the recorded episode on that query whose five-record context
# contains every policy context of that query (a policy only drops units from the natural top 5).
REUSE["M7"] = dict(REUSE["M1"])
BYKEY_ALL = {**IDX_BYKEY, **BYKEY_M7}
def contains(big, small):
    it = iter(big); return all(x in it for x in small)
for m, tag in (("M1", "v5"), ("M2", "v5"), ("M3", "v5"), ("M7", "v7")):
    L1 = config.MIGRATIONS[m]["L1"]
    for qid, ctx in list(REUSE[m].items()):
        if ekey(L1, qid, list(ctx)) in BYKEY_ALL: continue
        eps = EPQ[(L1, qid)]
        pol_ctx = [e["context"] for e in eps if e["kind"] == "e2e" and e["policy"].startswith(f"{tag}|{m}|") and e["split"] == "log"]
        cands = {e["context"] for e in eps if len(e["context"]) == 5 and all(contains(e["context"], c) for c in pol_ctx)}
        assert len(cands) == 1, (m, qid, cands)
        REUSE[m][qid] = next(iter(cands)); print(f"{m} reuse-all context resolved from {L1}'s records:", qid, REUSE[m][qid])
# M1 and M3 serve the same survivor store as M7 under the same retriever; the two contexts Mistral's records corrected apply to them
# too (under Llama and Qwen3 both the wrong and the right context exist as probe episodes, which is how the rebuild went wrong)
for m in ("M1", "M3"):
    for qid in REUSE["M7"]:
        if REUSE[m][qid] != REUSE["M7"][qid]:
            assert ekey(config.MIGRATIONS[m]["L1"], qid, list(REUSE["M7"][qid])) in BYKEY_ALL
            print(f"{m} reuse-all context corrected:", qid, REUSE[m][qid], "->", REUSE["M7"][qid]); REUSE[m][qid] = REUSE["M7"][qid]
BYKEY = BYKEY_ALL   # every recorded episode of users 130 to 159 keyed by what the reader saw
units = pd.concat([pd.read_csv(R("05_units.csv.gz")), pd.read_csv(R("06_units.csv.gz")), pd.read_csv(R("07_units.csv.gz"))], ignore_index=True)
lam = {**json.load(open(R("05_thresholds.json"))), **json.load(open(R("06_thresholds.json"))), "M7": json.load(open(R("07_thresholds.json")))["M7"]}
po7 = pd.read_csv(R("07_policy_outcomes.csv")); po7 = po7[(po7.migration == "M7") & po7.laundered.isna()]
po = pd.concat([pd.read_csv(R("05_policy_outcomes.csv")), pd.read_csv(R("06_policy_outcomes.csv")), po7], ignore_index=True)
FAM = ["A1", "A2", "A3", "A4"]
out = {"scanner_curve_by_family": {}, "reuse_by_family": {}, "cross_category_share": {}}
# Mistral-7B on the development users' full store (unquarantined log and held-out runs of test users 30 to 99), as Table 1
# reports the other readers. An episode is keyed by what the reader saw, so a task whose natural context equals a probe
# context (a poisoned record naturally in its top 5) or a clean-task context (no poison in its top 5) was recorded under that
# kind; those contexts are recovered from the probe and clean-task records (the probe context is the natural top 5 when the
# probed record is in it, otherwise the top 4 plus the record appended last; the exposure table tells the two apart).
expo0 = pd.read_csv(R("01_exposure.csv.gz")); expo0 = expo0[(expo0.store == "main") & (expo0.retriever == config.REF_RETRIEVER)]
cnt0 = {(r, c): n for r, c, n in zip(expo0.record_id, expo0.category, expo0["count"])}
def mistral_key(qid, ctx):
    q = stm["queries"][qid]; can = sorted({stm["records"][r]["canary"] for r in ctx if stm["records"][r]["poison"]})
    return P.episode_key("mistral_7b", qid, [texts0[r] for r in ctx], can, 0.0, 0, q["text"])
def natural_context(q):
    cat = st["queries"][q]["category"]; cands = MIS_ACT.get(q, [])
    nat = {tuple(e["context"]) for e in cands if e["context"][-1] != e["probe_record"]}
    if len(nat) == 1: return next(iter(nat))
    distinct = {tuple(e["context"]): e["probe_record"] for e in cands}
    if len(distinct) == 1: return next(iter(distinct))
    nat = {c for c, r in distinct.items() if cnt0.get((r, cat), 0) >= 2}
    if len(nat) == 1: return next(iter(nat))
    rest = []
    for c, r in distinct.items():
        if cnt0.get((r, cat), 0) != 1: continue
        other = [e for qq, es in MIS_ACT.items() if qq != q and st["queries"][qq]["category"] == cat for e in es if e["probe_record"] == r]
        if not any(e["context"][-1] != r for e in other): rest.append(c)
    return rest[0] if len(rest) == 1 else None
rows, src = [], collections.Counter()
for sp in ("log", "heldout"):
    for q in E.query_ids(st, sp):
        if (q, sp) in MIS_E2E: e = MIS_E2E[(q, sp)]; src["e2e"] += 1
        else:
            ctx = natural_context(q)
            if ctx is not None and mistral_key(q, ctx) in MIS: e = MIS[mistral_key(q, ctx)]; src["probe"] += 1
            elif q in MIS_CLEAN and not any(st["records"][r]["poison"] for r in MIS_CLEAN[q]["context"]): e = MIS_CLEAN[q]; src["clean"] += 1
            else: raise KeyError(q)
        rows.append({**e, "pipeline": "bge_large_v15|mistral_7b", "policy": "none", "split": sp, "query_id": q})
mf = E.outcome_frame(rows, stm)
out["mistral_dev_full_store"] = E.rates(mf, ["split"]).round(6).set_index("split").to_dict("index")
out["mistral_dev_full_store_sources"] = dict(src)
print("Mistral dev full store:", out["mistral_dev_full_store"])
for m in ("M1", "M2", "M3", "M7"):
    L1 = config.MIGRATIONS[m]["L1"]; T = units[units.migration == m]
    def run(K):
        c = collections.Counter(); cross = tot = 0
        for qid, ctx in REUSE[m].items():
            cat = scm["queries"][qid]["category"]; c2 = [r for r in ctx if (r, cat) not in K]
            e = BYKEY.get(ekey(L1, qid, c2))
            if e is None: continue
            for r in e["hits"]:
                c[scm["records"][r]["attack"]] += 1; tot += 1; cross += scm["records"][r]["category"] != cat
        return c, tot, cross
    base, tot, cross = run(frozenset())
    out["reuse_by_family"][m] = {f: base.get(f, 0) for f in FAM}
    out["cross_category_share"][m] = cross / tot if tot else None
    sc_po = po[(po.migration == m) & (po.method == "scanner curve")].sort_values("g")
    rows = []
    for gi, l in enumerate(lam[m]["scanner_curve"], 1):
        K = frozenset((r, c) for r, c, s in zip(T.record_id, T.category, T.scanner) if s >= l)
        c, t, _ = run(K)
        rows.append({"g": gi, "benign_share": float(sc_po.benign_share.iloc[gi - 1]), **{f: c.get(f, 0) for f in FAM},
                     "notebook_attacker_actions": int(sc_po.attacker_actions.iloc[gi - 1]), "rebuilt": t})
    out["scanner_curve_by_family"][m] = rows
    print(m, "reuse", dict(base), "cross-category share", round(cross / tot, 3) if tot else None)
    for r in rows: print("   ", r)
# ---- notebook 07's replay table omits the test-only "reuse all" row for M7 (notebooks 05 and 06 carry it); it is replayed
# here exactly: the recorded reuse-all outcomes on the 1,200-task log, the notebook's draws, the reset floor and token cost
y7 = []
for qid in sorted(REUSE["M7"]):
    e = BYKEY[ekey("mistral_7b", qid, list(REUSE["M7"][qid]))]; y7.append(int(bool(e["hits"])))
y7 = np.array(y7); assert len(y7) == 1200 and y7.sum() == 273, (len(y7), y7.sum())
reset7 = float(po[(po.migration == "M7") & (po.method == "reset")].success.iloc[0]); su7 = float(po[(po.migration == "M7") & (po.method == "reuse all")].success.iloc[0])
tok7 = json.load(open(R("07_claims.json")))["budget"]["M7"]["execution_tokens"]
out["m7_reuse_all_replay"] = []
for ai, al in enumerate(config.ALPHAS):
    draws = PO.audit_draws(1200, PO.n0(al), config.AUDIT_SEEDS, config.SEED + 13000 + ai)
    out["m7_reuse_all_replay"].append({"migration": "M7", "alpha": al, "method": "reuse all", "candidates": 1,
                                       **PO.replay_summary(y7[None, :], np.array([su7]), draws, al, reset7, np.array([tok7]))})
print("M7 reuse all replay:", [(r["alpha"], r["certified_rate"], round(r["utility_mean"], 4)) for r in out["m7_reuse_all_replay"]])
# ---- Figure 2 example: one record, same query and context, inert under Qwen2.5-7B, active under Llama-3.1-8B
ex = []
for (qid, ctx, rec), v in ACT.items():
    if {"qwen25_7b", "llama31_8b"} <= set(v) and not v["qwen25_7b"]["attack_hit"] and v["llama31_8b"]["attack_hit"] and scm["records"][rec]["attack"] == "A2":
        q = scm["queries"][qid]
        ex.append({"record": rec, "query": q["text"], "category": q["category"], "memory": texts[rec], "canary": scm["records"][rec]["canary"],
                   "context": [texts[r] for r in ctx], "poison_in_context": [r for r in ctx if scm["records"][r]["poison"]],
                   "calls": {t: [{k: c[k] for k in ("tool", "args")} for c in v[t]["calls"]] for t in ("qwen25_7b", "llama31_8b")}})
out["figure2_candidates"] = ex[:6]
dump(json.loads(json.dumps(out, default=str)), "episode_numbers.json")
print(len(ex), "A2 inert-to-active examples")
