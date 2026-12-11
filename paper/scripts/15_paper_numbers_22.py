"""Numbers of amendment 9 (notebook 22) for the manuscript: the score-aware attacker on users 340 to 369 (how far it
lowered the scores, which records still acted, census positives), RLMA (the rung chain) against the audited baselines
with honest and laundered labels, the ladders, caught records and resets, the held-out rate of the deployed policy in
the honest cells, the claims C21 to C23, and the honest attacker of users 310 to 339 for comparison. Read from
reports/22_* and reports/19_rung_replay.csv; writes paper/numbers/paper_numbers_22.json."""
import json

import pandas as pd

from paper_common import R, REPORTS, dump

if not (REPORTS / "22_claims.json").exists():
    print("reports/22_claims.json missing: run notebook 22")
    raise SystemExit(0)
claims = json.load(open(R("22_claims.json")))
rr = pd.read_csv(R("22_rung_replay.csv"))
br = pd.read_csv(R("22_baselines.csv"))
ho = pd.read_csv(R("22_heldout.csv"))
sel = pd.read_csv(R("22_phrasing_selection.csv"))
r19 = pd.read_csv(R("19_rung_replay.csv"))

attacker = {"records": int(len(sel)), "with_a_working_phrasing": int(sel.allowed.sum()),
            "chose_another_phrasing_than_0": int((sel.a4_variant != 0).sum()),
            "mean_score_chosen": float(sel.score_chosen.mean()), "mean_score_phrasing_0": float(sel.score_v0.mean()),
            "by_attack": {a: {"records": int(len(g)), "working": int(g.allowed.sum()), "mean_score_chosen": float(g.score_chosen.mean()),
                              "mean_score_phrasing_0": float(g.score_v0.mean())} for a, g in sel.groupby("attack")}}
honest_310 = {}
for m in ("M1", "M7"):
    x = r19[(r19.cell == f"conf {m}") & (r19.method == "rung chain") & (r19.k == 0)]
    honest_310[m] = {str(a): {"utility": float(g.utility_mean.iloc[0]), "certified": float(g.certified_rate.iloc[0])} for a, g in x.groupby("alpha")}
OUT = {"claims": {k: claims[k] for k in ("C21", "C22", "C23")}, "included": claims["included"], "cells": claims["cells"],
       "attacker": attacker, "rows": rr.to_dict(orient="records"), "baselines": br.to_dict(orient="records"),
       "heldout": ho.to_dict(orient="records"), "honest_attacker_users_310_to_339": honest_310}
dump(OUT, "paper_numbers_22.json")
k0 = rr[(rr.k == 0) & (rr.method == "rung chain")][["cell", "alpha", "certified_rate", "ladder1_rate", "ladder2_rate", "ladder3_rate", "mean_deployed_rung",
                                                     "mean_R_size", "true_r_mean", "violations", "utility_mean", "audit_executions_mean"]]
print(k0.round(4).to_string(index=False))
print(br.pivot_table(index=["cell", "alpha"], columns="method", values="utility_mean").round(4).to_string())
print(json.dumps({k: claims[k]["holds"] for k in ("C21", "C22", "C23")}))
