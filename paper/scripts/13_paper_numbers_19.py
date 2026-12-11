"""Numbers of amendment 7 (notebook 19) for the manuscript: the rung chain against amendment 5 and the two-tier procedure
on the development cells (users 190 to 219 and 160 to 189) and the confirmation cells (users 310 to 339), the
per-category rung chain, the claims C19 and C20, the cells' caught records and survivor-store rates. Read from
reports/19_*; writes paper/numbers/paper_numbers_19.json."""
import json

import pandas as pd

from paper_common import R, REPORTS, dump

if not (REPORTS / "19_claims.json").exists():
    print("reports/19_claims.json missing: run notebook 19")
    raise SystemExit(0)
claims = json.load(open(R("19_claims.json")))
rr = pd.read_csv(R("19_rung_replay.csv"))
cr = pd.read_csv(R("19_category_rung.csv"))
keep = ["cell", "set", "users", "migration", "alpha", "k", "method", "certified_rate", "ladder1_rate", "ladder2_rate", "ladder3_rate", "ladder1_last_rate",
        "later_repair_rate", "mean_deployed_rung", "mean_deployed_index", "mean_R_size", "true_r_mean", "true_r_max", "violations", "violation_rate", "c3_p_value",
        "utility_mean", "utility_sd", "audit_executions_mean"]
OUT = {"rows": rr[[c for c in keep if c in rr.columns]].to_dict(orient="records"), "category": cr.to_dict(orient="records"),
       "cells": claims["cells"], "reproduction": claims["reproduction"], "included_confirmation_cells": claims["included_confirmation_cells"],
       "C19": claims["C19"], "C20": claims["C20"]}
dump(OUT, "paper_numbers_19.json")
k0 = rr[(rr.k == 0)].pivot_table(index=["cell", "alpha"], columns="method", values="utility_mean")
print((100 * k0).round(2).to_string())
print("C19", claims["C19"]["holds"], "| C20", claims["C20"]["holds"], "| exercised", claims["C20"]["exercised"])
