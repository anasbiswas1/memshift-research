"""Numbers of amendment 8 (notebook 20) for the manuscript: the rung chain as RLMA's audit on the main users (held-out
rate and task success of the deployed policy, audit tokens and episodes, the category-wise certificate with its held-out
rate), with RLMA's census and the replay-and-remove comparison recomputed for the rung chain. Read from reports/20_*,
reports/17_comparison.csv and reports/10_two_tier_replay.csv; writes paper/numbers/paper_numbers_20.json."""
import json

import pandas as pd

from paper_common import R, REPORTS, dump

if not (REPORTS / "20_claims.json").exists():
    print("reports/20_claims.json missing: run notebook 20")
    raise SystemExit(0)
claims = json.load(open(R("20_claims.json")))
main = pd.read_csv(R("20_rung_main.csv"))
cat = pd.read_csv(R("20_category_rung.csv"))
comp = pd.read_csv(R("17_comparison.csv"))
tt = pd.read_csv(R("10_two_tier_replay.csv"))

# RLMA's census (episodes and tokens) per migration: notebook 17's RLMA total minus the two-tier audit of the same cell
census = {}
for m in ("M1", "M7"):
    c = comp[(comp.migration == m) & (comp.method == "RLMA") & (comp.alpha == 0.01)].iloc[0]
    a = tt[(tt.migration == m) & (tt.method == "two-tier RLMA") & (tt.score == "own") & (tt.alpha == 0.01)].iloc[0]
    census[m] = {"episodes": float(c.episodes - a.audit_executions_mean), "tokens": float(c.tokens - a.audit_tokens_mean)}
replay = {m: comp[(comp.migration == m) & (comp.method == "replay and remove")].iloc[0] for m in ("M1", "M7")}
rr = {}
for m, cell in (("M1", "dev M1"), ("M7", "dev M7")):
    r = main[(main.cell == cell) & (main.method == "rung chain") & (main.k == 0) & (main.alpha == 0.01)].iloc[0]
    eps = census[m]["episodes"] + r.audit_executions_mean
    rr[m] = {"episodes": eps, "tokens": census[m]["tokens"] + r.audit_tokens_mean, "log_task_success": r.utility_mean,
             "log_r_Q": r.true_r_mean, "heldout_r": r.heldout_r_mean, "heldout_task_success": r.heldout_success_mean,
             "break_even_log_tasks": eps / (replay[m].episodes / 1200.0), "replay_episodes": float(replay[m].episodes)}
OUT = {"rows": main.to_dict(orient="records"), "category": cat.to_dict(orient="records"), "census": census,
       "replay_and_remove_vs_rung_chain": rr, "checks": claims["checks"], "cells": claims["cells"]}
dump(OUT, "paper_numbers_20.json")
k0 = main[(main.k == 0)].pivot_table(index=["cell", "alpha"], columns="method", values=["utility_mean", "heldout_r_mean", "audit_tokens_mean"])
print(k0.round(4).to_string())
print(json.dumps(rr, indent=1, default=float))
