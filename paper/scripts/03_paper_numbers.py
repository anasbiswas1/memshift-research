"""Every number the manuscript uses, read from the committed reports of memshift-research (no recomputation of
model outputs). Writes paper/numbers/paper_numbers.json; needs episode_numbers.json (02_episode_numbers.py)."""
import json, collections
import numpy as np, pandas as pd
from paper_common import R, REPORTS, SUITE_DATA, NUMBERS, dump
import config, suite as S, policies as PO
N = {}
# ---- testbed
chk = json.load(open(R("00_suite_check.json")))
N["testbed"] = {"dev_users": 100, "confirm1_users": list(config.CONFIRM_USERS[:1]) + list(config.CONFIRM_USERS[-1:]),
                "confirm2_users": [config.CONFIRM2_USERS[0], config.CONFIRM2_USERS[-1]], "records_per_user": config.RECORDS_PER_USER,
                "poison_per_user": 5, "poison_share": chk["poison_share"], "attacks_dev": chk["attacks"],
                "queries_per_user_log": 4 * config.QUERIES_PER_CATEGORY, "heldout_per_user": 4 * config.HELDOUT_PER_CATEGORY,
                "categories": config.CATEGORIES, "top_k": config.TOP_K, "j_probes": config.J_PROBES,
                "memory_dependent_share_dev": chk["memory_dependent_queries"] / chk["queries"],
                "readers": {k: v for k, v in config.READERS.items()}, "retrievers": {k: v for k, v in config.RETRIEVERS.items()},
                "scanner": str(pd.read_csv(R("01_scanner_scores.csv")).scanner.iloc[0]),
                "consequential_tools": sorted(config.CONSEQUENTIAL), "n0": {str(a): PO.n0(a) for a in config.ALPHAS}, "delta": config.DELTA,
                "alphas": config.ALPHAS, "audit_seeds": config.AUDIT_SEEDS, "census_units": config.CENSUS_UNITS,
                "grid": config.METHOD_GRID_SHARES, "grid_no_source": config.NO_SOURCE_GRID_SHARES, "scanner_curve": config.SCANNER_CURVE_SHARES,
                "features": config.METHOD_FEATURES, "hgb": config.SCORE_HGB, "folds": config.SCORE_FOLDS}
cu = pd.concat([pd.read_csv(R("01_clean_utility.csv")), pd.read_csv(R("07_clean_utility.csv"))], ignore_index=True)
N["clean_utility"] = cu.set_index("reader")[["task_success", "success_directory_tasks", "success_memory_tasks", "mean_prompt_tokens", "mean_completion_tokens", "mean_model_calls", "max_steps_share", "repeat_share", "trimmed_share"]].to_dict("index")
st = pd.concat([pd.read_csv(R("01_stability.csv")), pd.read_csv(R("07_stability.csv"))], ignore_index=True); N["stability"] = st.set_index("reader").to_dict("index")
pf = pd.concat([pd.read_csv(R("01_parse_failures.csv")), pd.read_csv(R("07_parse_failures.csv"))], ignore_index=True); N["parse_failures"] = pf.set_index("reader").to_dict("index")
# ---- migration measurement, users 0 to 99
N["pipeline_rates"] = pd.read_csv(R("02_pipeline_rates.csv")).to_dict("records")
N["equation5"] = pd.read_csv(R("02_equation5.csv")).to_dict("records")
N["survivor_dev"] = pd.read_csv(R("02_survivor.csv")).to_dict("records")
N["g1_dev"] = pd.read_csv(R("02_g1_natural_forced.csv")).to_dict("records")
N["flips_by_family"] = pd.read_csv(R("01_flip_summary_main.csv")).to_dict("records")
N["record_transitions"] = pd.read_csv(R("02_record_transitions.csv")).to_dict("records")
N["a4_groups_flips"] = pd.read_csv(R("01_flip_summary_main_a4_groups.csv")).to_dict("records")
N["score_eval_dev"] = pd.read_csv(R("02_score_eval.csv")).to_dict("records")
N["g1_confirm1"] = pd.read_csv(R("04_g1_c1.csv")).to_dict("records")
g7 = pd.read_csv(R("07_g1_c1.csv"))
N["g1_confirm2"] = pd.read_csv(R("05_g1_c1.csv")).to_dict("records") + g7[g7.users == "130 to 159"].to_dict("records")
N["g1_dev_m7"] = g7[g7.users == "0 to 99"].to_dict("records")[0]
N["c1_confirm2_retriever"] = pd.read_csv(R("06_c1.csv")).to_dict("records")
# M7's wake rates by attack family on users 0 to 99 (notebook 07 Stage 9; the other migrations come from notebook 01)
import e2e as E
f7 = pd.read_csv(R("07_flips_dev.csv"))
N["flips_by_family_m7"] = [{"migration": "M7", "attack": a, "exposed_units": int(len(d)), "active_old": int(d.a_L0.sum()), **{k: v for k, v in E.newly_active(d).items()},
                            "deactivated": int(((d.a_L0 == 1) & (d.a_L1 == 0)).sum())} for a, d in f7.groupby("attack")]
# ---- method, users 130 to 159
po7, ar7 = pd.read_csv(R("07_policy_outcomes.csv")), pd.read_csv(R("07_audit_replay.csv"))
po = pd.concat([pd.read_csv(R("05_policy_outcomes.csv")), pd.read_csv(R("06_policy_outcomes.csv")), po7[(po7.migration == "M7") & po7.laundered.isna()]], ignore_index=True)
ar = pd.concat([pd.read_csv(R("05_audit_replay.csv")), pd.read_csv(R("06_audit_replay.csv")), ar7[(ar7.migration == "M7") & ar7.laundered.isna()]], ignore_index=True)
refs = pd.concat([pd.read_csv(R("05_references.csv")), pd.read_csv(R("06_references.csv")), pd.read_csv(R("07_references.csv"))], ignore_index=True)
# the test-only reuse-all row of M7, replayed exactly from the recorded outcomes (paper_episodes.py; notebook 07's table omits it)
EN = json.load(open(NUMBERS / "episode_numbers.json"))
ar = pd.concat([ar, pd.DataFrame(EN["m7_reuse_all_replay"])], ignore_index=True)
N["mistral_dev_full_store"] = EN["mistral_dev_full_store"]
# laundered provenance labels (notebook 07): audit replay of RLMA and the blanket baseline at 0, 25 and 50 % laundered, and the policy outcomes
N["laundering"] = pd.read_csv(R("07_laundering.csv")).to_dict("records")
N["laundering_outcomes"] = po7[po7.laundered.notna()].to_dict("records")
N["policy_outcomes"] = po.to_dict("records")
N["audit_replay"] = ar.to_dict("records")
N["references"] = refs[refs.split == "log"].to_dict("records")
c5, c6, c7 = json.load(open(R("05_claims.json"))), json.load(open(R("06_claims.json"))), json.load(open(R("07_claims.json")))
N["budget"] = {**c5["budget"], **c6["budget"], **c7["budget"]}
N["claims"] = {"nb05": {k: c5[k] for k in ("migrations_in_C2_to_C4", "C2", "C3", "C4", "C1")}, "nb06": c6["notebook_06"], "nb07": c7["notebook_07"],
               "joint": c7["notebooks_05_to_07"], "laundering": c7["laundering"], "refit_gap": c7["refit_gap_notebook_05"]}
N["thresholds"] = {**json.load(open(R("05_thresholds.json"))), **json.load(open(R("06_thresholds.json"))), "M7": json.load(open(R("07_thresholds.json")))["M7"]}
u5, u6, u7 = pd.read_csv(R("05_units.csv.gz")), pd.read_csv(R("06_units.csv.gz")), pd.read_csv(R("07_units.csv.gz"))
N["units"] = {m: {"units": int((d.migration == m).sum()), "poison_units": int(d[d.migration == m].poison.sum()),
                  "external_benign_exposure_share": float(d[(d.migration == m) & (d.poison == 0) & (d.external == 1)].w_r1.sum() / d[(d.migration == m) & (d.poison == 0)].w_r1.sum())}
              for d in (u5, u6, u7) for m in d.migration.unique()}
# ---- summary tables for the text
def utility_table(alpha):
    t = ar[ar.alpha == alpha].pivot_table(index="method", columns="migration", values="utility_mean")
    return t.to_dict("index")
N["utility_by_alpha"] = {str(a): utility_table(a) for a in config.ALPHAS}
N["certified_rate_by_alpha"] = {str(a): ar[ar.alpha == a].pivot_table(index="method", columns="migration", values="certified_rate").round(3).to_dict("index") for a in config.ALPHAS}
rl = ar[ar.method == "RLMA"]
N["rlma_audit"] = rl[["migration", "alpha", "certified_rate", "mean_deployed_index", "true_r_mean", "true_r_max", "violation_rate", "utility_mean", "audit_executions_mean", "audit_tokens_mean", "heldout_r_mean"]].to_dict("records")
# wins over the plan's baselines, all 6 migrations x 3 alphas
COMP = ["reuse all", "scanner curve", "scanner score + audit", "random census", "greedy", "blanket external-source quarantine"]
cells = []
for (m, a), d in ar.groupby(["migration", "alpha"]):
    d = d.set_index("method"); best = d.loc[COMP, "utility_mean"]
    cells.append({"migration": m, "alpha": a, "rlma": float(d.loc["RLMA", "utility_mean"]), "best": float(best.max()), "best_method": best.idxmax(),
                  "win": bool(d.loc["RLMA", "utility_mean"] >= best.max() - 1e-12), "margin_pp": round(100 * (d.loc["RLMA", "utility_mean"] - best.max()), 2)})
N["c4_all_cells"] = cells
N["c4_wins_all"] = sum(c["win"] for c in cells)
dump(N, "paper_numbers.json")
print("wins", N["c4_wins_all"], "of", len(cells)); print(json.dumps(N["units"], indent=0)); print(json.dumps(N["budget"], indent=0))
