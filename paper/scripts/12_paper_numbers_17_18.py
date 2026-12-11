"""Numbers of amendment 6 for the manuscript: replay and remove against RLMA (notebook 17, reports/17_claims.json and
17_comparison.csv) and the category-wise audit (notebook 18, reports/18_category_audit.json), read from the committed
reports. Writes paper_numbers_17_18.json. Runs with whichever of the two reports exists and says which is missing."""
import json

import pandas as pd

from paper_common import R, REPORTS, dump

OUT = {"replay_and_remove": None, "category_audit": None}

# ------------------------------------------------------------------ 17: replay and remove
if (REPORTS / "17_claims.json").exists():
    c17 = json.load(open(R("17_claims.json")))
    comp = pd.read_csv(R("17_comparison.csv"))
    rounds = pd.read_csv(R("17_rounds.csv"))
    cells = {}
    for m in ("M1", "M2", "M7"):
        b = comp[(comp.migration == m) & (comp.method == "replay and remove")].iloc[0].to_dict()
        rl = {str(r.alpha): r.to_dict() for _, r in comp[(comp.migration == m) & (comp.method == "RLMA")].iterrows()}
        rr = rounds[rounds.migration == m].sort_values("round")
        cells[m] = {"users": c17["cells"][m]["users"], "clean": bool(b["clean"]), "rounds": int(b["rounds"]), "records_removed": int(b["records_removed"]),
                    "removed_per_round": [int(x) for x in rr.records_acting], "attacked_per_round": [int(x) for x in rr.attacked_tasks],
                    "success_per_round": [float(x) for x in rr.task_success],
                    "log_task_success": float(b["log_task_success"]), "log_r_Q": float(b["log_r_Q"]),
                    "heldout_r": float(b.get("heldout_r", float("nan"))), "heldout_task_success": float(b.get("heldout_task_success", float("nan"))),
                    "episodes": float(b["episodes"]), "tokens": float(b["tokens"]), "episodes_per_log_task": float(b["episodes_per_log_task"]),
                    "rlma": {a: {"certified_rate": float(v["certified_rate"]), "log_task_success": float(v["log_task_success"]), "log_r_Q": float(v["log_r_Q"]),
                                 "heldout_r": float(v["heldout_r"]), "heldout_task_success": float(v["heldout_task_success"]),
                                 "episodes": float(v["episodes"]), "tokens": float(v["tokens"]), "break_even_log_tasks": float(v["break_even_log_tasks"]),
                                 "utility_gap_points": 100 * (float(b["log_task_success"]) - float(v["log_task_success"])),
                                 "cost_ratio_at_testbed": float(b["episodes"]) / float(v["episodes"])} for a, v in rl.items()}}
    OUT["replay_and_remove"] = {"cells": cells, "break_even": c17["D6"]["break_even"], "census_episodes_counted_for_rlma": c17["D6"]["census_episodes_counted_for_rlma"]}
    print("17: replay and remove", {m: (v["rounds"], v["records_removed"], round(v["log_task_success"], 4), round(v["heldout_r"], 4)) for m, v in cells.items()})
else:
    print("reports/17_claims.json missing: replay and remove not written (run notebook 17)")

# ------------------------------------------------------------------ 18: the category-wise audit
if (REPORTS / "18_category_audit.json").exists():
    c18 = json.load(open(R("18_category_audit.json")))
    OUT["category_audit"] = c18
    for m, cell in c18["cells"].items():
        for key, v in cell["audits"].items():
            print("18:", m, key, "utility", round(v["utility_mean"], 4), "aggregate", round(v["aggregate_utility"], 4), "gain", round(100 * (v["utility_mean"] - v["aggregate_utility"]), 2),
                  "all certified", v["certified_all_categories_rate"], "violations", v["violations_overall"])
else:
    print("reports/18_category_audit.json missing: category audit not written (run notebook 18)")

dump(OUT, "paper_numbers_17_18.json")
print("paper/numbers/paper_numbers_17_18.json written")
