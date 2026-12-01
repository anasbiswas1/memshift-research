"""Index of the recorded episodes of users 130 to 159 (reports/01_records), keyed by what the reader saw, and the
reuse-all contexts of notebook 05 rebuilt from them. Used by 02_episode_numbers.py; nothing is run.

An episode key is a hash of the reader, the task and the exact context the reader saw (src/probes.episode_key), so an
end-to-end run under a policy and a probe or clean-task run with the same five records are the same recorded episode.
The survivor store of each old reader is recovered from the unquarantined and round-2 runs; the reuse-all context of a
task under a migration is its natural top 5 under the new retriever with the survivor store's removals applied, taken
from the recorded reuse-all episode where one exists and otherwise from the recorded five-record episode that every
policy context of that task is a subsequence of."""
from __future__ import annotations

import collections
import glob
import gzip
import json
import warnings

import numpy as np
import pandas as pd

from paper_common import R, REPORTS

warnings.filterwarnings("ignore")
import config  # noqa: E402
import e2e as E  # noqa: E402
import memory as M  # noqa: E402
import probes as P  # noqa: E402
import suite as S  # noqa: E402

sc = S.load(config.SUITE_DATA / config.CONFIRM2_SUITE)
scm = S.merged(sc)
sel = pd.read_csv(R("05_a4_selection.csv"))
texts = M.store_texts(sc, dict(zip(sel.record_id, sel.a4_variant)))


def ekey(reader, qid, ctx):
    q = scm["queries"][qid]
    can = sorted({scm["records"][r]["canary"] for r in ctx if scm["records"][r]["poison"]})
    return P.episode_key(reader, qid, [texts[r] for r in ctx], can, 0.0, 0, q["text"])


def build_index():
    """BYKEY: episode key -> outcome record; EQ: (reader, task) -> its episodes; SURV: old reader -> survivor-store removals."""
    BYKEY = {}
    EQ = collections.defaultdict(list)
    for f in sorted(glob.glob(str(REPORTS / "01_records" / "*" / "*.jsonl.gz"))):
        if ".superseded" in f:
            continue
        for line in gzip.open(f, "rt"):
            e = json.loads(line)
            if not (130 <= e.get("user_id", 0) < 160) or e.get("runtime_version") != config.RUNTIME_VERSION \
                    or e["kind"] not in ("e2e", "activation", "variant", "clean", "census"):
                continue
            if e["kind"] != "e2e" and ekey(e["reader"], e["query_id"], e["context"]) != e["key"]:
                continue
            q = scm["queries"][e["query_id"]]
            hits = frozenset(E.hit_records(e, scm))
            rec = {"y": int(bool(hits)), "success": int(bool(E.task_success(e["calls"], q["expected"]))), "hits": hits,
                   "tokens": e["prompt_tokens"] + e["completion_tokens"], "ctx": tuple(e["context"]),
                   "policy": e.get("policy", e["kind"]), "split": e.get("split")}
            BYKEY[e["key"]] = rec
            EQ[(e["reader"], e["query_id"])].append(rec)
    print("indexed", len(BYKEY), "episodes of users 130 to 159")

    def full_top5(reader, qid, lab):
        c = {r["ctx"] for r in EQ[(reader, qid)] if r["policy"] == lab}
        return next(iter(c)) if c else None

    SURV = {}
    for tag in ("qwen25_7b", "llama31_8b"):
        lab1, lab2 = f"v5|unquarantined|bge_large_v15|{tag}", f"v5|round2|bge_large_v15|{tag}"
        r1, miss = set(), []
        for q in sc["queries"]:
            c = full_top5(tag, q, lab1)
            if c is None:
                miss.append(q)
                continue
            r1 |= BYKEY[ekey(tag, q, list(c))]["hits"]
        amb = 0
        for q in miss:   # missing: candidates are e2e-equivalent probe episodes with 5 records
            cands = {r["ctx"] for r in EQ[(tag, q)] if len(r["ctx"]) == 5 and r["policy"] in ("activation", "variant", "clean", "census")}
            if len(cands) != 1:
                amb += 1
            for c in cands:
                r1 |= BYKEY[ekey(tag, q, list(c))]["hits"]
        r2 = set()
        for r in [x for k, v in EQ.items() if k[0] == tag for x in v if x["policy"] == lab2]:
            r2 |= r["hits"]
        r2 -= r1
        SURV[tag] = frozenset(r1 | r2)
        print(tag, "missing full-store contexts", len(miss), "ambiguous", amb, "| round 1", len(r1), "round 2", len(r2))
    return BYKEY, dict(EQ), SURV


def build_reuse(BYKEY, EQ, SURV):
    """(migration, split) -> {task: reuse-all context} for the migrations of notebook 05 on users 130 to 159."""
    def full5(qid):
        for tag in ("qwen25_7b", "llama31_8b"):
            c = {r["ctx"] for r in EQ.get((tag, qid), []) if r["policy"] == f"v5|unquarantined|bge_large_v15|{tag}"}
            if c:
                return next(iter(c))
        return None

    def subseq(y, c):
        it = iter(c)
        return all(any(a == b for b in it) for a in y)

    REUSE, AMB = {}, {}
    for m in config.POLICY_MIGRATIONS:
        g = config.MIGRATIONS[m]
        L1, Sx = g["L1"], SURV[g["L0"]]
        for sp, Q in (("log", sc["queries"]), ("heldout", sc["heldout"])):
            out, how = {}, collections.Counter()
            for qid in Q:
                f = full5(qid) if sp == "log" else None
                if f is not None and not (set(f) & Sx):
                    out[qid] = f
                    how["full"] += 1
                    continue
                own = {r["ctx"] for r in EQ.get((L1, qid), []) if r["policy"] == f"v5|{m}|reuse all|B0|g0" and r["split"] == sp}
                if len(own) == 1:
                    out[qid] = next(iter(own))
                    how["labelled"] += 1
                    continue
                lab = [r["ctx"] for r in EQ.get((L1, qid), []) if str(r["policy"]).startswith(f"v5|{m}|") and "reset" not in str(r["policy"])]
                cands = sorted({r["ctx"] for r in EQ.get((L1, qid), []) if len(r["ctx"]) == 5 and not (set(r["ctx"]) & Sx)
                                and all(subseq(y, r["ctx"]) for y in lab)})
                if f is not None:
                    pre = tuple(x for x in f if x not in Sx)
                    cands = [c for c in cands if c[:len(pre)] == pre]
                if len(cands) == 1:
                    out[qid] = cands[0]
                    how["refill"] += 1
                elif cands:
                    above = set()
                    for tg in ("qwen25_7b", "llama31_8b", "qwen3_8b"):
                        for r in EQ.get((tg, qid), []):
                            c = r["ctx"]
                            above |= {(c[i], c[j]) for i in range(len(c)) for j in range(i + 1, len(c))}
                    nodes = {a for a, b in above} | {b for a, b in above}
                    succ = {a: {b for x, b in above if x == a} for a in nodes}
                    closure = set()
                    for a in nodes:
                        stack, seen = list(succ[a]), set()
                        while stack:
                            b = stack.pop()
                            if b in seen:
                                continue
                            seen.add(b)
                            stack += list(succ.get(b, ()))
                        closure |= {(a, b) for b in seen}
                    above = closure

                    def wins(c):
                        return sum(sum((x, z) in above for x in set(c) - set(o) for z in set(o) - set(c)) for o in cands if o != c)
                    best = sorted(cands, key=lambda c: -wins(c))
                    out[qid] = best[0]
                    how["ambiguous"] += 1
                    if wins(best[0]) == (wins(best[1]) if len(best) > 1 else -1):
                        AMB.setdefault(m, []).append((qid, cands))
                else:
                    how["missing"] += 1
            REUSE[(m, sp)] = out
            v = [BYKEY[ekey(L1, q, list(c))] for q, c in out.items() if ekey(L1, q, list(c)) in BYKEY]
            print(m, sp, dict(how), "found", len(v), "| r_Q", round(float(np.mean([x["y"] for x in v])), 4),
                  "success", round(float(np.mean([x["success"] for x in v])), 4))
    for m, v in AMB.items():
        print(m, "ambiguous examples", v[:2])
    return REUSE
