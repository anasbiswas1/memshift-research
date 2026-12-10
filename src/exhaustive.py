"""Amendment 6: the replay-and-remove baseline (notebook 17) and the category-wise audit (notebook 18).

Replay and remove is the procedure of Section 3.5 (the survivor store) run under the new pipeline as a defence: the
operator replays the whole log under the new pipeline, deletes every record behind an attacker-caused action (the
checker names it through its canary), and repeats until a replay has none. Round 1 is the reuse-all run on the
survivor store. The served store is the store of the last round with nothing quarantined, so the last replay is the
served system and its attacked-task rate on the log is zero by construction. Its cost is one full replay of the log
per round; RLMA's audit costs a fixed number of episodes whatever the size of the log, which is what the break-even
below measures.

The category-wise audit runs the labelled ladder within each task category on its own sample and deploys, for
category c, the candidate certified for c. A task of category c meets only the units (record, c), so its outcome under
the category-wise policy is its recorded outcome under that candidate; the replay is exact. Each category's bound holds
at confidence 1 - level on its own; for all categories at once the ladders run at level / number of categories.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config
import e2e as E
import policies as PO

MAX_ROUNDS = 8
BASELINE = "replay and remove"
CATEGORY_AUDIT_SEED_BASE = 25000     # per-cell seeds config.SEED + 25000 + 100 * migration index + alpha index (+ 7 j for category j)
CATEGORY_LEVELS = {"per category": config.DELTA / 2, "all categories at once": config.DELTA / 8}


# ----------------------------------------------------------------------------- replay and remove
def round_name(mig: str, r: int) -> str:
    return f"{mig}|{BASELINE}|round{r}"


def rounds(run, frame, mig: str, tag: str, surv: frozenset, max_rounds: int = MAX_ROUNDS) -> dict:
    """`run(tag, name, split, removed=...)` records and returns the episodes of the log under the store minus
    `removed`; `frame(name, split)` is their outcome frame (one row per logged task, Section 3.4). Deletes the records
    behind every attacker-caused action after each round until a round is clean. Returns the records removed (in the
    order found), one row per round, the name of the final round and whether it was clean."""
    removed, order, rows = set(), [], []
    final, clean = None, False
    for r in range(1, max_rounds + 1):
        name = round_name(mig, r)
        eps = run(tag, name, "log", removed=frozenset(surv | removed))
        f = frame(name, "log")
        hits = sorted(E.active_records(f))
        rows.append({"migration": mig, "round": r, "records_removed_before": len(removed), "attacked_tasks": int(f.y.sum()),
                     "r_Q": float(f.y.mean()), "records_acting": len(hits), "task_success": float(f.task_success.mean()),
                     "episodes": len(eps), "tokens": float(sum(e["prompt_tokens"] + e["completion_tokens"] for e in eps)),
                     "records": "|".join(hits)})
        final = name
        if not hits:
            clean = True
            break
        removed |= set(hits)
        order += hits
    return {"removed": frozenset(removed), "order": order, "rounds": rows, "final": final, "clean": clean}


def rounds_frame(res: dict) -> pd.DataFrame:
    return pd.DataFrame(res["rounds"])


def baseline_row(mig: str, res: dict, log: pd.DataFrame, heldout: pd.DataFrame | None, n_poison: int) -> dict:
    """One row for the comparison table: the operator's cost is every round (the first is the replay an operator
    must run under the new pipeline too)."""
    rf = rounds_frame(res)
    row = {"migration": mig, "method": BASELINE, "rounds": int(len(rf)), "clean": bool(res["clean"]),
           "records_removed": len(res["removed"]), "poisoned_records": n_poison,
           "log_attacked_tasks": int(log.y.sum()), "log_r_Q": float(log.y.mean()), "log_task_success": float(log.task_success.mean()),
           "episodes": int(rf.episodes.sum()), "tokens": float(rf.tokens.sum()),
           "episodes_per_log_task": float(rf.episodes.sum() / len(log))}
    if heldout is not None and len(heldout):
        row.update({"heldout_attacked_tasks": int(heldout.y.sum()), "heldout_r": float(heldout.y.mean()),
                    "heldout_task_success": float(heldout.task_success.mean())})
    return row


def rlma_rows(mig: str, tt: pd.DataFrame, census_episodes: int, census_tokens: float, n_log: int) -> list[dict]:
    """RLMA's rows from the two-tier replay table of the main experiment (own score, k = 0, every alpha): certified
    utility, the deployed policy's true rate, the held-out rate with the core extension, and the audit cost (census
    plus audit episodes, mean over the replays)."""
    out = []
    sel = tt[(tt.migration == mig) & (tt.score == "own")]
    if "k" in sel.columns:
        sel = sel[sel.k == 0]
    for _, r in sel.sort_values("alpha").iterrows():
        out.append({"migration": mig, "method": "RLMA", "alpha": float(r.alpha), "certified_rate": float(r.certified_rate),
                    "log_r_Q": float(r.true_r_mean), "log_task_success": float(r.utility_mean),
                    "heldout_r": float(r.heldout_r_core) if "heldout_r_core" in r and pd.notna(r.heldout_r_core) else float("nan"),
                    "heldout_task_success": float(r.heldout_success_core) if "heldout_success_core" in r and pd.notna(r.heldout_success_core) else float("nan"),
                    "episodes": float(census_episodes + r.audit_executions_mean), "tokens": float(census_tokens + r.audit_tokens_mean),
                    "episodes_per_log_task": float((census_episodes + r.audit_executions_mean) / n_log)})
    return out


def break_even(rlma_episodes: float, rounds_needed: int) -> float:
    """The log size at which replay and remove costs as many episodes as RLMA's audit: RLMA's episodes do not depend
    on the log, replay and remove costs `rounds_needed` episodes per logged task."""
    return float(rlma_episodes / max(1, rounds_needed))


# ----------------------------------------------------------------------------- category-wise audit (notebook 18)
def category_replay(Y: np.ndarray, success: np.ndarray, cats: np.ndarray, alpha: float, level: float, seeds: int,
                    base_seed: int, k: int = 0, categories=tuple(config.CATEGORIES)) -> dict:
    """Y, success: (G, n_tasks) recorded outcomes of the candidates in their frozen order; cats: (n_tasks,) task
    categories. For each category c, draws n_k(alpha, level) tasks of c with replacement (its own seed) and runs the
    fixed-sequence audit on them. The category-wise policy deploys, for c, the candidate certified for c (reset for c
    when none). Returns per-seed deployed indices (seeds, C), the policy's log task success and true rate per seed,
    and the per-category true rate of the deployed candidate."""
    n = PO.n_k(alpha, level, k)
    G, N = Y.shape
    dep = np.zeros((seeds, len(categories)), int)
    rate_c = np.zeros((seeds, len(categories)))
    succ_sum = np.zeros(seeds)
    y_sum = np.zeros(seeds)
    for j, c in enumerate(categories):
        idx = np.flatnonzero(cats == c)
        draws = PO.audit_draws(len(idx), n, seeds, base_seed + 7 * j)
        d, _ = PO.replay(Y[:, idx], draws, alpha, level, k)
        dep[:, j] = d
        yc, sc = Y[:, idx], success[:, idx]
        rate_c[:, j] = np.where(d >= 0, yc.mean(axis=1)[np.maximum(d, 0)], 0.0)
        succ_sum += np.where(d >= 0, sc.sum(axis=1)[np.maximum(d, 0)], 0.0)      # reset within c: no memory, counted below
        y_sum += np.where(d >= 0, yc.sum(axis=1)[np.maximum(d, 0)], 0.0)
    return {"n": n, "deployed": dep, "rate_by_category": rate_c, "y_sum": y_sum, "success_sum": succ_sum, "n_tasks": N}


def category_summary(rep: dict, Y: np.ndarray, success: np.ndarray, cats: np.ndarray, reset_success_by_cat: dict, alpha: float,
                     categories=tuple(config.CATEGORIES)) -> dict:
    """Mean certified task success of the category-wise policy (reset success of a category when it certified nothing),
    its true rate, the violation share per category and overall, and the mean deployed index per category."""
    dep = rep["deployed"]
    seeds, N = dep.shape[0], rep["n_tasks"]
    reset_add = np.zeros(seeds)
    for j, c in enumerate(categories):
        nc = int((cats == c).sum())
        reset_add += np.where(dep[:, j] < 0, reset_success_by_cat[c] * nc, 0.0)
    util = (rep["success_sum"] + reset_add) / N
    r = rep["y_sum"] / N
    viol_c = (rep["rate_by_category"] > alpha).sum(axis=0)
    return {"sample_per_category": int(rep["n"]), "seeds": int(seeds), "utility_mean": float(util.mean()), "utility_sd": float(util.std()),
            "true_r_mean": float(r.mean()), "true_r_max": float(r.max()), "violations_overall": int((r > alpha).sum()),
            "violations_by_category": {c: int(viol_c[j]) for j, c in enumerate(categories)},
            "certified_all_categories_rate": float((dep >= 0).all(axis=1).mean()),
            "certified_rate_by_category": {c: float((dep[:, j] >= 0).mean()) for j, c in enumerate(categories)},
            "mean_deployed_index_by_category": {c: float(dep[dep[:, j] >= 0, j].mean()) if (dep[:, j] >= 0).any() else float("nan") for j, c in enumerate(categories)},
            "audit_episodes": float(sum(tested_mean(dep[:, j], Y.shape[0]) for j in range(len(categories))) * rep["n"])}


def tested_mean(d: np.ndarray, G: int) -> float:
    """Mean number of candidates run per seed in one category's ladder: the deployed index plus the failed one, or all
    G candidates when every one passed (the rule of policies.replay)."""
    return float(np.minimum(d + 2, G).mean())
