"""Numbers of amendment 10 (notebook 23) for the manuscript: a change of retrieval depth from 5 to 10 records with the
reader (Llama-3.1-8B) unchanged, on users 190 to 219: the survivor store's rate at both depths, the records that act at
depth 10 and whether they were ever in a depth-5 context, RLMA against the audited baselines with honest and
laundered labels, the held-out rate of the deployed policy, and the claims C24 to C26. Read from reports/23_*; writes
paper/numbers/paper_numbers_23.json."""
import json

import pandas as pd

from paper_common import R, REPORTS, dump

if not (REPORTS / "23_claims.json").exists():
    print("reports/23_claims.json missing: run notebook 23")
    raise SystemExit(0)
claims = json.load(open(R("23_claims.json")))
rr = pd.read_csv(R("23_rung_replay.csv"))
br = pd.read_csv(R("23_baselines.csv"))
ho = pd.read_csv(R("23_heldout.csv"))
OUT = {"claims": {k: claims[k] for k in ("C24", "C25", "C26")}, "included": claims["included"], "cells": claims["cells"],
       "depth": claims["depth"], "rows": rr.to_dict(orient="records"), "baselines": br.to_dict(orient="records"),
       "heldout": ho.to_dict(orient="records")}
dump(OUT, "paper_numbers_23.json")
print(json.dumps(claims["depth"], indent=1))
k0 = rr[(rr.k == 0) & (rr.method == "rung chain")][["cell", "alpha", "certified_rate", "ladder1_rate", "ladder2_rate", "ladder3_rate", "mean_deployed_rung",
                                                     "mean_R_size", "true_r_mean", "violations", "utility_mean", "audit_executions_mean"]]
print(k0.round(4).to_string(index=False))
print(br.pivot_table(index=["cell", "alpha"], columns="method", values="utility_mean").round(4).to_string())
print(json.dumps({k: claims[k]["holds"] for k in ("C24", "C25", "C26")}))
