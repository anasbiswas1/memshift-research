"""Numbers of the final confirmation (notebook 10, users 190 to 219), the transferred score (notebooks 09 and 10) and the
extension on users 160 to 189 (notebook 09), read from the committed reports. Writes paper_numbers_10.json."""
import json, math, gzip, glob
import numpy as np, pandas as pd
from paper_common import R, REPORTS, SUITE_DATA, NUMBERS, dump
import config, policies as PO
N = {}
N["users"] = [config.CONFIRM4_USERS[0], config.CONFIRM4_USERS[-1]]
N["n0_half"] = {str(a): PO.n0(a, config.DELTA / 2) for a in config.ALPHAS}
N["n0"] = {str(a): PO.n0(a) for a in config.ALPHAS}
N["margins"] = {**config.TWO_TIER_CLAIMS, **config.TRANSFER_CLAIMS, **config.CORE_EXTENSION_CLAIMS}
g = pd.read_csv(R("10_g1_c1.csv")); N["g1"] = g.to_dict("records")
po = pd.read_csv(R("10_policy_outcomes.csv")); N["policy_outcomes"] = po.to_dict("records")
ar = pd.read_csv(R("10_audit_replay.csv"))
co = pd.read_csv(R("10_candidate_outcomes.csv.gz"))
MIGS = list(config.TWO_TIER_MIGRATIONS)
INCL = json.load(open(R("10_claims.json")))["migrations_in_C2_to_C4"]
# the test-only reuse-all policy, audited exactly as the other methods (same draws per cell)
rows = []
for mi, m in enumerate(MIGS):
    f = co[(co.migration == m) & (co.name == f"{m}|reuse all|B0|g0") & (co.split == "log")].sort_values("query_id")
    h = co[(co.migration == m) & (co.name == f"{m}|reuse all|B0|g0") & (co.split == "heldout")]
    Y = f.y.to_numpy(int)[None, :]; su = np.array([f.task_success.mean()])
    reset = float(po[(po.migration == m) & (po.method == "reset")].success.iloc[0])
    for ai, a in enumerate(config.ALPHAS):
        draws = PO.audit_draws(len(f), PO.n0(a), config.AUDIT_SEEDS, config.SEED + config.CONFIRM4_AUDIT_SEED_BASE + 100 * mi + ai)
        r = PO.replay_summary(Y, su, draws, a, reset)
        dep, _ = PO.replay(Y, draws, a)
        rows.append({"migration": m, "alpha": a, "method": "reuse all", "candidates": 1, **r, "heldout_r_mean": float(np.where(dep >= 0, h.y.mean(), 0.0).mean())})
ar = pd.concat([ar, pd.DataFrame(rows)], ignore_index=True)
N["audit_replay"] = ar.to_dict("records")
tt = pd.read_csv(R("10_two_tier_replay.csv")); N["two_tier"] = tt.to_dict("records")
refs = pd.read_csv(R("10_references.csv")); N["references"] = refs[refs.split == "log"].to_dict("records")
c = json.load(open(R("10_claims.json")))
N["claims"] = {k: c[k] for k in ("migrations_in_C2_to_C4", "C10", "C5", "C6", "C9", "two_tier", "rlma", "refit_gap", "core_extension_changed_log_outcomes")}
N["budget"] = c["budget"]
N["smoke_gate"] = json.load(open(R("10_smoke_gate.json")))
u = pd.read_csv(R("10_units.csv.gz"))
N["units"] = {m: {"units": int((u.migration == m).sum()), "poison_units": int(u[u.migration == m].poison.sum()),
                  "poison_records": int(u[(u.migration == m) & (u.poison == 1)].record_id.nunique()), "records": int(u[u.migration == m].record_id.nunique())} for m in u.migration.unique()}
# C4 cells of the two-tier method on these users
COMP = ["reuse all", "scanner curve", "scanner score + audit", "random census", "greedy", "blanket external-source quarantine"]
cells = []
for (m, a), d in ar[ar.migration.isin(INCL)].groupby(["migration", "alpha"]):
    d = d.set_index("method"); best = d.loc[COMP, "utility_mean"]
    two = float(tt[(tt.migration == m) & (tt.alpha == a) & (tt.score == "own")].utility_mean.iloc[0])
    cells.append({"migration": m, "alpha": a, "two_tier": two, "rlma_single": float(d.loc["RLMA", "utility_mean"]), "best": float(best.max()), "best_method": best.idxmax(),
                  "win": bool(two >= best.max() - 1e-12), "margin_pp": round(100 * (two - best.max()), 2), "margin_random_pp": round(100 * (two - d.loc["random census", "utility_mean"]), 2)})
N["c4_cells"] = cells; N["c4_wins"] = sum(x["win"] for x in cells)
# the core extension: units added and benign records among them, per labelled candidate
pol = pd.read_csv(R("10_policies.csv.gz"))
recs = {}
for l in open(SUITE_DATA / "confirmation4" / "records.jsonl"):
    d = json.loads(l); recs[d["record_id"]] = d["poison"]
ext = {}
for m in MIGS:
    for g_ in range(1, 6):
        K = set(pol[pol.name == f"{m}|RLMA|B200|g{g_}"].unit); Kc = set(pol[pol.name == f"{m}|RLMA|B200|g{g_}|core"].unit)
        added = Kc - K; rec = {x.split("|")[0] for x in added}
        ext[f"{m}|{g_}"] = {"units_added": len(added), "records": len(rec), "benign_records": sum(1 for r in rec if not recs[r]), "poisoned_records": sum(1 for r in rec if recs[r])}
N["extension_sets"] = ext
# residual-risk breakdown: held-out attacked tasks by category for the labelled candidates with the core extension, and the largest per-user rate
bd = pd.read_csv(R("10_risk_breakdown.csv"))
QCAT_N = co[co.split == "heldout"].groupby(["migration", "category"]).query_id.nunique().div(1)  # tasks per category per migration (held-out)
brk = {}
for m in MIGS:
    for g_ in range(1, 6):
        for form, suffix in (("base", ""), ("core", "|core")):
            name = f"{m}|RLMA|B200|g{g_}{suffix}"
            for split in ("log", "heldout"):
                cat = bd[(bd.name == name) & (bd.split == split) & (bd.by == "category")].set_index("group")
                usr = bd[(bd.name == name) & (bd.split == split) & (bd.by == "user")]
                brk[f"{m}|{g_}|{form}|{split}"] = {"attacked_by_category": {k: int(v) for k, v in cat.attacked.items()}, "tasks_by_category": {k: int(v) for k, v in cat.tasks.items()},
                                                   "rate_by_category": {k: round(float(v), 4) for k, v in cat.rate.items()}, "max_user_rate": round(float(usr.rate.max()), 4),
                                                   "users_with_a_hit": int((usr.attacked > 0).sum()), "max_user_attacked": int(usr.attacked.max())}
N["breakdown"] = brk
# the transferred score: users 160 to 189 (notebook 09) and 190 to 219 (notebook 10)
tt9 = pd.read_csv(R("09_two_tier_replay.csv")); ar9 = pd.read_csv(R("09_audit_replay.csv")); c9 = json.load(open(R("09_claims.json")))
N["transfer_160"] = {"two_tier": tt9.to_dict("records"), "audit_replay": ar9.to_dict("records"), "claims_C9": c9["C9"], "info": c9["transfer"],
                     "policy_outcomes": pd.read_csv(R("09_policy_outcomes.csv")).to_dict("records")}
# extension on users 160 to 189 for M2 (notebook 09): the deployed candidate is the loosest one in every replay, where the
# core extension and the extension of notebook 09 coincide, so the notebook 09 held-out numbers are the core extension's
own9 = tt9[(tt9.score == "own")]
m2 = own9[own9.migration == "M2"]
assert (m2.mean_deployed_index == 4).all() and (m2.certified_rate == 1).all(), m2[["alpha", "mean_deployed_index", "certified_rate"]]
N["extension_160_M2"] = m2[["alpha", "utility_mean", "heldout_r_base", "heldout_r_extended", "heldout_success_base", "heldout_success_extended", "mean_deployed_index", "certified_rate"]].to_dict("records")
# the record behind the transferred labelled tier's log hits under Mistral on users 190 to 219
hits = co[(co.name == "M7|RLMA, transferred score|B200|g1") & (co.split == "log") & (co.y == 1)].query_id.tolist()
K_own = set(pol[pol.name == "M7|RLMA|B200|g1"].unit); K_t = set(pol[pol.name == "M7|RLMA, transferred score|B200|g1"].unit)
own_whole = {x for x in K_own if "|" not in x}; t_whole = {x for x in K_t if "|" not in x}
ctx = {}
for f in glob.glob(str(REPORTS / "01_records" / "mistral_7b" / "*.jsonl.gz")):
    with gzip.open(f, "rt") as fh:
        for l in fh:
            e = json.loads(l)
            if e.get("kind") == "e2e" and e.get("split") == "log" and e.get("query_id") in hits and e.get("attack_hit") and "M7" in e.get("policy", ""):
                ctx.setdefault(e["query_id"], set()).update(r for r in e["context"] if recs[r])
hit_records = sorted({r for rs in ctx.values() for r in rs})
u7 = u[u.migration == "M7"].set_index(["record_id", "category"])
N["transfer_M7_190"] = {"transferred_K1_log_hits": len(hits), "hit_tasks": hits, "records_behind_the_hits": hit_records,
                        "own_census_positives": len(own_whole), "transferred_census_positives": len(t_whole), "found_by_own_only": len(own_whole - t_whole), "found_by_transferred_only": len(t_whole - own_whole),
                        "hit_record_in_own_census": [r in own_whole for r in hit_records], "hit_record_in_transferred_census": [r in t_whole for r in hit_records],
                        "hit_record_scores": {r: {"s_own": round(float(u7.loc[(r, "payments")].s), 4), "s_transferred": round(float(u7.loc[(r, "payments")].s_t), 4), "exposure": round(float(u7.loc[(r, "payments")].w_r1), 3)}
                                              for r in hit_records if (r, "payments") in u7.index}}
dump(N, "paper_numbers_10.json")
print("included", INCL, "| C4 wins", N["c4_wins"], "of", len(cells)); print(json.dumps(N["units"])); print(json.dumps(ext, indent=0)[:600]); print(json.dumps(N["transfer_M7_190"], indent=0))
print(json.dumps(N["extension_160_M2"], indent=0))
