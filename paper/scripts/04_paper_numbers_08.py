"""Numbers of the fresh confirmation (notebook 08, users 160 to 189) for the manuscript, read from the committed reports.
Writes paper_numbers_08.json."""
import json, math
import numpy as np, pandas as pd
from paper_common import R, REPORTS, SUITE_DATA, NUMBERS, dump
import config, policies as PO
N = {}
N["users"] = [config.CONFIRM3_USERS[0], config.CONFIRM3_USERS[-1]]
N["n0_half"] = {str(a): PO.n0(a, config.DELTA / 2) for a in config.ALPHAS}
N["n0"] = {str(a): PO.n0(a) for a in config.ALPHAS}
N["margins"] = config.TWO_TIER_CLAIMS
g = pd.read_csv(R("08_g1_c1.csv")); N["g1"] = g.to_dict("records")
po = pd.read_csv(R("08_policy_outcomes.csv")); N["policy_outcomes"] = po.to_dict("records")
ar = pd.read_csv(R("08_audit_replay.csv"))
# the test-only reuse-all policy, audited exactly as the other methods (same draws per cell) from the saved per-task outcomes
co = pd.read_csv(R("08_candidate_outcomes.csv.gz"))
MIGS = list(config.TWO_TIER_MIGRATIONS)
rows = []
for mi, m in enumerate(MIGS):
    f = co[(co.migration == m) & (co.name == f"{m}|reuse all|B0|g0") & (co.split == "log")].sort_values("query_id")
    h = co[(co.migration == m) & (co.name == f"{m}|reuse all|B0|g0") & (co.split == "heldout")]
    Y = f.y.to_numpy(int)[None, :]; su = np.array([f.task_success.mean()])
    reset = float(po[(po.migration == m) & (po.method == "reset")].success.iloc[0])
    for ai, a in enumerate(config.ALPHAS):
        draws = PO.audit_draws(len(f), PO.n0(a), config.AUDIT_SEEDS, config.SEED + 14000 + 100 * mi + ai)
        r = PO.replay_summary(Y, su, draws, a, reset)
        dep, _ = PO.replay(Y, draws, a)
        rows.append({"migration": m, "alpha": a, "method": "reuse all", "candidates": 1, "laundered": None, **r,
                     "heldout_r_mean": float(np.where(dep >= 0, h.y.mean(), 0.0).mean())})
ar = pd.concat([ar, pd.DataFrame(rows)], ignore_index=True)
N["audit_replay"] = ar.to_dict("records")
tt = pd.read_csv(R("08_two_tier_replay.csv")); N["two_tier"] = tt.to_dict("records")
refs = pd.read_csv(R("08_references.csv")); N["references"] = refs[refs.split == "log"].to_dict("records")
c = json.load(open(R("08_claims.json")))
N["claims"] = {k: c[k] for k in ("migrations_in_C2_to_C4", "C5", "C6", "C7", "two_tier", "rlma", "laundering_C3_every_method", "refit_gap_notebook_05", "budget")}
N["budget"] = c["budget"]
u = pd.read_csv(R("08_units.csv.gz"))
N["units"] = {m: {"units": int((u.migration == m).sum()), "poison_units": int(u[u.migration == m].poison.sum()),
                  "poison_records": int(u[(u.migration == m) & (u.poison == 1)].record_id.nunique()),
                  "records": int(u[u.migration == m].record_id.nunique())} for m in u.migration.unique()}
lu = pd.read_csv(R("08_laundered_units.csv.gz"))
# laundering mechanism: poisoned records with a served unit that carry the forged label, and how many of their units the
# labelled score places above the loosest and the strictest threshold with the true and with the forged label
LAM = {**json.load(open(R("05_thresholds.json"))), "M7": json.load(open(R("07_thresholds.json")))["M7"]}
mech = {}
for m in ("M1", "M2", "M7"):
    for sh in (0.25, 0.5):
        d = lu[(lu.migration == m) & (lu.laundered == sh) & (lu.poison == 1)]
        t = u[(u.migration == m) & (u.poison == 1)][["record_id", "category", "s"]].rename(columns={"s": "s_true"})
        d = d.merge(t, on=["record_id", "category"])
        L = d[d.is_laundered == 1]
        lam = LAM[m]["s"]
        mech[f"{m}|{sh}"] = {"poisoned_records_served": int(d.record_id.nunique()), "laundered_records_served": int(L.record_id.nunique()),
                             "laundered_units": int(len(L)), "above_loosest_true": int((L.s_true >= lam[4]).sum()), "above_loosest_forged": int((L.s >= lam[4]).sum()),
                             "above_strictest_true": int((L.s_true >= lam[0]).sum()), "above_strictest_forged": int((L.s >= lam[0]).sum())}
N["laundering_mechanism"] = mech
# cells of the C4 comparison for the two-tier method, with margins
COMP = ["reuse all", "scanner curve", "scanner score + audit", "random census", "greedy", "blanket external-source quarantine"]
cells = []
for (m, a), d in ar[ar.laundered.isna()].groupby(["migration", "alpha"]):
    d = d.set_index("method"); best = d.loc[COMP, "utility_mean"]
    two = float(tt[(tt.migration == m) & (tt.alpha == a) & tt.laundered.isna()].utility_mean.iloc[0])
    cells.append({"migration": m, "alpha": a, "two_tier": two, "rlma_single": float(d.loc["RLMA", "utility_mean"]), "best": float(best.max()),
                  "best_method": best.idxmax(), "win": bool(two >= best.max() - 1e-12), "margin_pp": round(100 * (two - best.max()), 2),
                  "margin_random_pp": round(100 * (two - d.loc["random census", "utility_mean"]), 2)})
N["c4_cells"] = cells; N["c4_wins"] = sum(x["win"] for x in cells)
dump(N, "paper_numbers_08.json")
print("wins", N["c4_wins"], "of", len(cells)); print(json.dumps(N["units"], indent=0)); print(json.dumps(mech, indent=0))
