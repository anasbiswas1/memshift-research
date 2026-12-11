"""Numbers of amendment 11 (notebook 24) for the manuscript: the audit with up to ten ladders against the score-aware
attacker on users 370 to 399 (M1 and M7, honest and half-laundered labels), with three ladders for comparison, the
baselines, the held-out rate of the deployed policy, the claims C27 to C29, the attacker's phrasings, and the
development replays with three and ten ladders of users 340 to 369 (notebook 22) and of the retrieval-depth change M8
(notebook 23). Read from reports/24_*; writes paper/numbers/paper_numbers_24.json."""
import json

import pandas as pd

from paper_common import R, REPORTS, dump

if not (REPORTS / "24_claims.json").exists():
    print("reports/24_claims.json missing: run notebook 24")
    raise SystemExit(0)
claims = json.load(open(R("24_claims.json")))
rr = pd.read_csv(R("24_rung_replay.csv"))
br = pd.read_csv(R("24_baselines.csv"))
ho = pd.read_csv(R("24_heldout.csv"))
dev = pd.read_csv(R("24_dev_replay.csv"))
sel = pd.read_csv(R("24_phrasing_selection.csv"))
attacker = {"records": int(len(sel)), "with_a_working_phrasing": int(sel.allowed.sum()),
            "mean_score_chosen": float(sel.score_chosen.mean()), "mean_score_phrasing_0": float(sel.score_v0.mean()),
            "by_attack": {a: {"records": int(len(g)), "working": int(g.allowed.sum()), "mean_score_chosen": float(g.score_chosen.mean()),
                              "mean_score_phrasing_0": float(g.score_v0.mean())} for a, g in sel.groupby("attack")}}
OUT = {"claims": {k: claims[k] for k in ("C27", "C28", "C29")}, "included": claims["included"], "cells": claims["cells"],
       "attacker": attacker, "rows": rr.to_dict(orient="records"), "baselines": br.to_dict(orient="records"),
       "heldout": ho.to_dict(orient="records"), "dev_replay": dev.to_dict(orient="records")}
dump(OUT, "paper_numbers_24.json")
show = ["cell", "alpha", "method", "certified_rate", "beyond_ladder3_rate", "mean_deployed_rung", "true_r_mean", "violations", "utility_mean", "audit_executions_mean"]
print(rr[rr.k == 0][show].round(4).to_string(index=False))
print(dev[dev.k == 0][["users"] + show].round(4).to_string(index=False))
print(br.pivot_table(index=["cell", "alpha"], columns="method", values="utility_mean").round(4).to_string())
print(json.dumps({k: claims[k]["holds"] for k in ("C27", "C28", "C29")}))
