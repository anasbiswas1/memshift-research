"""What the repair adds on the two hard sets (users 250 to 279 and 280 to 309, laundered 25 and 50 per cent), replayed
exactly on the committed outcomes of notebooks 14 and 15 with the committed audit seeds. Methods, all at confidence 1 - delta:
  single fallback      labelled ladder at delta/2 on S1; if K1 fails, the unrepaired label-free candidates on the same S1 at delta/2
  retry, no repair     labelled ladder at delta/2 on S1; then the unrepaired label-free candidates on fresh S2 at delta/4; then again on fresh S3
  one repaired ladder  (2.1b, committed) labelled ladder; then the label-free candidates repaired with R at delta/2 on a fresh sample
  budget k = 2         (committed two-tier at k = 2) no repair, one sample of n_2 tasks, at most two attacker actions allowed
  chain                (committed) the method
The two-tier k = 0 rows must reproduce the committed ones (seed check). Writes paper_numbers_ablation.json."""
import json
import numpy as np, pandas as pd
from paper_common import R, REPORTS, SUITE_DATA, NUMBERS, dump
import config, suite as S, e2e as E, policies as PO
TA, TB = "RLMA", "RLMA without the provenance label"

def qids_of(suite_name):
    sc = S.load(config.SUITE_DATA / suite_name)
    return E.query_ids(sc, "log", set(sc["users"]))

def per_task(co, name, qids):
    f = co[co.name == name].set_index("query_id").loc[qids]
    return f.y.to_numpy(int), f.task_success.to_numpy(int)

def fixed_sequence(Y, draws, alpha, level, k):
    """Deployed index per seed for a fixed candidate order Y (candidates x tasks) on draws (seeds x n): -1 when the first fails."""
    X = Y[:, draws].sum(axis=2)                      # candidates x seeds
    ok = X <= k
    dep = np.full(draws.shape[0], -1)
    for s in range(draws.shape[0]):
        g = 0
        while g < Y.shape[0] and ok[g, s]:
            g += 1
        dep[s] = g - 1
    tested = np.where(dep >= 0, np.minimum(dep + 2, Y.shape[0]), 1)
    return dep, tested

OUT = {"rows": [], "seed_check": {}}
sets = (("250 to 279", "14_candidate_outcomes.csv.gz", "15_dev_three_ladder_replay.csv", config.CONFIRM6_SUITE, config.CONFIRM6_AUDIT_SEED_BASE),
        ("280 to 309", "15_candidate_outcomes.csv.gz", "15_three_ladder_replay.csv", config.CONFIRM7_SUITE, config.CONFIRM7_AUDIT_SEED_BASE))
for users, co_file, saved_file, suite_name, seed_base in sets:
    co = pd.read_csv(R(co_file)); co = co[(co.migration == "M7") & (co.split == "log")]
    saved = pd.read_csv(R(saved_file)); qids = qids_of(suite_name); nq = len(qids)
    reset = float(co[co.name == "M7|reset"].task_success.mean())
    for ci, (cell, sh) in ((2, ("laundered 0.25", 0.25)), (3, ("laundered 0.5", 0.5))):
        A = [f"M7|RLMA, {int(sh * 100)}% laundered|B200|g{g}" for g in range(1, 6)]; B = [f"M7|{TB}|B200|g{g}" for g in range(1, 6)]
        YA = np.stack([per_task(co, n, qids)[0] for n in A]); SA = np.array([per_task(co, n, qids)[1].mean() for n in A])
        YB = np.stack([per_task(co, n, qids)[0] for n in B]); SB = np.array([per_task(co, n, qids)[1].mean() for n in B])
        rB = YB.mean(axis=1)
        for ai, al in enumerate(config.ALPHAS):
            for k in config.PASS_KS:
                seed = config.SEED + seed_base + 1000 * k + 100 * ci + ai
                d = [PO.audit_draws(nq, PO.n_k(al, lv, k), config.AUDIT_SEEDS, seed + 7 * j) for j, lv in enumerate(config.THREE_LADDER_LEVELS)]
                d2 = PO.audit_draws(nq, PO.n_k(al, config.DELTA / 2, k), config.AUDIT_SEEDS, seed + 3)
                # seed check: the committed two-tier row
                two = PO.two_tier_summary(YA, SA, YB, SB, d2, al, reset, k=k)
                sv = saved[(saved.cell == cell) & (saved.alpha == al) & (saved.k == k) & (saved.method == config.TWO_TIER_NAME)].iloc[0]
                OUT["seed_check"][f"{users}|{cell}|{al}|{k}"] = float(abs(two["utility_mean"] - sv.utility_mean) + abs(two["certified_rate"] - sv.certified_rate))
                if k != 0:
                    continue
                # retry without repair: ladder 1 on d[0] (labelled, fails when K1 has a hit), ladder 2 unrepaired B on d[1], ladder 3 unrepaired B on d[2]
                dep1, t1 = fixed_sequence(YA, d[0], al, config.THREE_LADDER_LEVELS[0], k)
                dep2, t2 = fixed_sequence(YB, d[1], al, config.THREE_LADDER_LEVELS[1], k)
                dep3, t3 = fixed_sequence(YB, d[2], al, config.THREE_LADDER_LEVELS[2], k)
                n1, n2, n3 = d[0].shape[1], d[1].shape[1], d[2].shape[1]
                seeds = d[0].shape[0]
                u = np.empty(seeds); r = np.empty(seeds); eps = np.empty(seeds); lad = np.empty(seeds, int)
                for s in range(seeds):
                    if dep1[s] >= 0:
                        u[s], r[s], eps[s], lad[s] = SA[dep1[s]], YA[dep1[s]].mean(), t1[s] * n1, 1
                    elif dep2[s] >= 0:
                        u[s], r[s], eps[s], lad[s] = SB[dep2[s]], rB[dep2[s]], n1 + t2[s] * n2, 2
                    elif dep3[s] >= 0:
                        u[s], r[s], eps[s], lad[s] = SB[dep3[s]], rB[dep3[s]], n1 + n2 + t3[s] * n3, 3
                    else:
                        u[s], r[s], eps[s], lad[s] = reset, 0.0, n1 + n2 + n3, 0
                cert = lad > 0
                OUT["rows"].append({"users": users, "cell": cell, "alpha": al, "k": 0, "method": "retry without repair", "certified_rate": float(cert.mean()),
                                    "from_ladder2": float((lad == 2).mean()), "from_ladder3": float((lad == 3).mean()), "utility_mean": float(u.mean()),
                                    "true_r_mean": float(r.mean()), "violation_rate": float((r > al).mean()), "audit_executions_mean": float(eps.mean())})
                # committed rows for the same cell
                for meth, name in (("single fallback", config.TWO_TIER_NAME), ("one repaired ladder at delta/2", config.SKIP_ABLATION_NAME), ("chain", config.CHAIN_NAME)):
                    for kk in (0, 1, 2):
                        row = saved[(saved.cell == cell) & (saved.alpha == al) & (saved.k == kk) & (saved.method == name)].iloc[0]
                        OUT["rows"].append({"users": users, "cell": cell, "alpha": al, "k": kk, "method": meth, "certified_rate": float(row.certified_rate),
                                            "utility_mean": float(row.utility_mean), "true_r_mean": float(row.true_r_mean), "violation_rate": float(row.violation_rate),
                                            "audit_executions_mean": float(row.audit_executions_mean), "sample_size": (int(row.sample_size) if ("sample_size" in row and pd.notna(row.sample_size)) else None)})
        # the strictest label-free candidate's true rate and the zero-hit pass probability on 368 tasks
        OUT[f"label_free_K1|{users}|{cell}"] = {"attacked_tasks": int(YB[0].sum()), "rate": float(rB[0]), "pass_prob_368": float((1 - rB[0]) ** PO.n0(0.01, config.DELTA / 2)),
                                                 "pass_prob_437": float((1 - rB[0]) ** PO.n0(0.01, config.DELTA / 4)), "n_368": int(PO.n0(0.01, config.DELTA / 2)), "n_437": int(PO.n0(0.01, config.DELTA / 4))}
mx = max(OUT["seed_check"].values()); print("largest two-tier reproduction gap", mx); assert mx < 1e-9
dump(OUT, "paper_numbers_ablation.json")
t = pd.DataFrame(OUT["rows"]); t = t[(t.alpha == 0.01)]
print(t[["users", "cell", "k", "method", "certified_rate", "utility_mean", "true_r_mean", "violation_rate", "audit_executions_mean"]].to_string())
print({k: v for k, v in OUT.items() if k.startswith("label_free_K1")})
