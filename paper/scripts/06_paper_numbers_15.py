"""Numbers for the manuscript from notebooks 11 to 15: the pass rule and the joint certificate (11),
the repair chain of amendment 5 replayed exactly on the recorded outcomes of users 160 to 189 and the transferred cell of
users 190 to 219 (12), users 220 to 249 (13), users 250 to 279 (14 and 15) and users 280 to 309 (15), with the two-tier
procedure and the single-fallback ablation on the same samples. Writes paper_numbers_15.json."""
import json, re
import numpy as np, pandas as pd
from paper_common import R, REPORTS, SUITE_DATA, NUMBERS, dump
import config, suite as S, e2e as E, policies as PO
OUT = {}
MIG_OF = {"confirmation3": "160 to 189", "confirmation4": "190 to 219", "confirmation5": "220 to 249", "confirmation6": "250 to 279", "confirmation7": "280 to 309"}
SUITE_OF = {"confirmation3": config.CONFIRM3_SUITE, "confirmation4": config.CONFIRM4_SUITE, "confirmation5": config.CONFIRM5_SUITE, "confirmation6": config.CONFIRM6_SUITE, "confirmation7": config.CONFIRM7_SUITE}

def qids_of(suite_name):
    sc = S.load(config.SUITE_DATA / suite_name)
    return E.query_ids(sc, "log", set(sc["users"]))

def summary_row(s):
    keep = ["certified_rate", "ladder1_rate", "ladder2_rate", "ladder3_rate", "label_free_ladder2_rate", "labelled_skipped_rate", "mean_R_size", "mean_R2_size",
            "mean_deployed_index", "true_r_mean", "true_r_max", "violations", "violation_rate", "c3_p_value", "utility_mean", "audit_executions_mean", "fallback_rate", "certified_from_fallback_rate"]
    return {k: (float(s[k]) if k in s and s[k] is not None else None) for k in keep}

# ------------------------------------------------------------------ 11: pass rule and joint certificate
pr = pd.read_csv(R("11_pass_rule.csv")); ja = pd.read_csv(R("11_joint_audit.csv"))
OUT["pass_rule"] = [{"users": MIG_OF[r.users], "migration": r.migration, "alpha": r.alpha, "k": int(r.k), "audit": r.audit, "method": r.method, "sample_size": int(r.sample_size),
                     "certified_rate": r.certified_rate, "utility_mean": r.utility_mean, "audit_executions_mean": r.audit_executions_mean, "violations": int(r.violations), "violation_rate": r.violation_rate, "c3_p_value": r.c3_p_value}
                    for r in pr.itertuples()]
OUT["joint_audit"] = [{"users": MIG_OF[r.users], "migration": r.migration, "alpha": r.alpha, "k": int(r.k), "pool": r.pool, "pool_size": int(r.pool_size), "sample_size": int(r.sample_size),
                       "certified_rate": r.certified_rate, "fallback_rate": r.fallback_rate, "true_r_pool_mean": r.true_r_pool_mean, "violations": int(r.violations), "violation_rate": r.violation_rate,
                       "r_log_mean": r.r_log_mean, "r_heldout_mean": r.r_heldout_mean, "utility_log": r.utility_log, "utility_heldout_when_certified": r.utility_heldout_when_certified, "audit_executions_mean": r.audit_executions_mean}
                      for r in ja.itertuples()]
OUT["sample_sizes"] = json.load(open(R("11_claims.json")))["sample_sizes"]
worst = pr.sort_values("violation_rate", ascending=False).iloc[0]
OUT["largest_violation_share_any_method"] = {"users": MIG_OF[worst.users], "migration": worst.migration, "alpha": float(worst.alpha), "k": int(worst.k), "method": worst.method, "violation_rate": float(worst.violation_rate), "p_value": float(worst.c3_p_value)}

# ------------------------------------------------------------------ the chain replayed on recorded outcomes
def ladder_from(base, names, out_rows, qids, Hlist, with_hits=False):
    """RepairedLadder for `names` (candidates in order) from per-task base outcomes `base[name] -> (y, s[, hits])` and the
    recorded repaired contexts `out_rows` (candidate, query_id, submask, y, task_success[, hit_records])."""
    pos = {r: i for i, r in enumerate(Hlist)}
    m3 = lambda recs: sum(1 << pos[r] for r in recs if r in pos)
    base_y = np.stack([base[n][0] for n in names]); base_s = np.stack([base[n][1] for n in names]); var = []
    for n in names:
        rows = out_rows[out_rows.candidate == n]; lst = []
        for qid, g in rows.groupby("query_id"):
            qi = qids.index(qid)
            if with_hits:
                table = {int(a): (int(y), int(s), m3([x for x in (h.split("|") if isinstance(h, str) else []) if x])) for a, y, s, h in zip(g.submask, g.y, g.task_success, g.hit_records)}
            else:
                table = {int(a): (int(y), int(s)) for a, y, s in zip(g.submask, g.y, g.task_success)}
            lst.append((qi, max(table), table))
        var.append(lst)
    bh = [m3(h) for h in base[names[0]][2]] if with_hits else None
    return PO.RepairedLadder(base_y, base_s, var, base_hits=bh)

def per_task(co, name, qids):
    f = co[co.name == name].set_index("query_id").loc[qids]
    hits = [[r for r in (h.split("|") if isinstance(h, str) else []) if r] for h in f.hit_records] if "hit_records" in f else None
    return f.y.to_numpy(int), f.task_success.to_numpy(int), hits

def replay_cells(cells, seed_fn, draws4=False, with_hits=False, saved=None, label=""):
    """cells: list of dicts with keys users, migration, score, laundered, A (names), B (names), base, hits1 lists, H, user_mask, out_rows, reset, ci.
    Replays the chain, the 2.1 three-ladder (labelled first), the 2.1b ablation (needs a fourth sample) and two-tier on the cell's seeds."""
    rows = []
    for c in cells:
        qids = c["qids"]; nq = len(qids); base = c["base"]
        Y1 = np.stack([base[n][0] for n in c["A"]]); S1 = np.stack([base[n][1] for n in c["A"]])
        YB = np.stack([base[n][0] for n in c["B"]]); SB = np.stack([base[n][1] for n in c["B"]])
        hits1 = PO.hit_mask(c["hits1"], c["H"])
        LA = ladder_from(base, c["A"], c["out_rows"], qids, c["H3"], with_hits)
        L3 = ladder_from(base, c["B"], c["out_rows"], qids, c["H3"], with_hits)
        for k in config.PASS_KS:
            for ai, al in enumerate(config.ALPHAS):
                seed = seed_fn(c, k, ai)
                levels = tuple(config.THREE_LADDER_LEVELS) + ((config.SKIP_LEVEL,) if draws4 else ())
                d = tuple(PO.audit_draws(nq, PO.n_k(al, lv, k), config.AUDIT_SEEDS, seed + 7 * j) for j, lv in enumerate(levels))
                d2 = PO.audit_draws(nq, PO.n_k(al, config.DELTA / 2, k), config.AUDIT_SEEDS, seed + 3)
                common = {"users": MIG_OF[c["users"]], "migration": c["migration"], "score": c["score"], "laundered": c["laundered"], "cell": c.get("cell"), "alpha": al, "k": k,
                          "records_behind_K1_hits": len(c["H"]), "user_labelled_records_behind_hits": bin(c["user_mask"]).count("1"), "K1_attacked_tasks": int(Y1[0].sum())}
                try:
                    rep = PO.repair_chain_replay(Y1, S1, hits1, LA, L3, d[:3], al, k=k, user_label_mask=c["user_mask"])
                    chain = summary_row(PO.three_ladder_summary(rep, d[:3], al, c["reset"])); chain["ladder3_needed_without_contexts"] = False
                except AssertionError:
                    chain = {"ladder3_needed_without_contexts": True}
                rows.append({**common, "method": "chain", **chain})
                three = PO.three_ladder_summary(PO.three_ladder_replay(Y1, S1, hits1, LA, L3, d[:3], al, k=k), d[:3], al, c["reset"])
                rows.append({**common, "method": "three-ladder labelled first", **summary_row(three)})
                if draws4:
                    skip = PO.three_ladder_summary(PO.three_ladder_replay(Y1, S1, hits1, LA, L3, d, al, k=k, user_label_mask=c["user_mask"], skip_labelled=True), d, al, c["reset"])
                    rows.append({**common, "method": "one repaired ladder at delta/2", **summary_row(skip)})
                    order = PO.three_ladder_summary(PO.three_ladder_replay(Y1, S1, hits1, LA, L3, d[:3], al, k=k, user_label_mask=c["user_mask"]), d[:3], al, c["reset"])
                    rows.append({**common, "method": "three-ladder label-aware order", **summary_row(order)})
                two = PO.two_tier_summary(Y1, S1.mean(axis=1), YB, SB.mean(axis=1), d2, al, c["reset"], k=k)
                rows.append({**common, "method": "two-tier", **summary_row(two)})
        print(f"{label} {c['users']} {c['migration']} {c['score']} {c['laundered']}: replayed")
    return rows

def check(rows, saved, pairs, label, keys=("migration", "laundered", "alpha", "k")):
    """Every (new method, saved method) pair must agree on certification and utility for every cell, alpha and k."""
    df = pd.DataFrame(rows); keys = list(keys)
    for new, old in pairs:
        a = df[df.method == new].set_index(keys).sort_index()
        b = saved[saved.method == old].set_index(keys).sort_index().loc[a.index]
        gap = float(np.nanmax(np.abs(a.utility_mean.to_numpy(float) - b.utility_mean.to_numpy(float)))) + float(np.nanmax(np.abs(a.certified_rate.to_numpy(float) - b.certified_rate.to_numpy(float))))
        print(f"  {label}: {new} against saved {old}: largest difference {gap:.2e}")
        assert gap < 1e-9, (label, new, old, gap)

# ---- notebook 12 cells: users 160 to 189 laundering (M1, M2, M7 at 25 and 50 per cent) and the transferred cell of users 190 to 219
o12 = pd.read_csv(R("12_repair_outcomes.csv.gz")); h12 = pd.read_csv(R("12_repair_hits.csv")); r12 = pd.read_csv(R("12_repair_replay.csv"))
r12["laundered"] = r12.laundered.fillna(-1); o12["laundered"] = o12.laundered.fillna(-1); h12["laundered"] = h12.laundered.fillna(-1)
co8 = pd.read_csv(R("08_candidate_outcomes.csv.gz")); co10 = pd.read_csv(R("10_candidate_outcomes.csv.gz"))
u8 = pd.read_csv(R("08_units.csv.gz")); u10 = pd.read_csv(R("10_units.csv.gz"))
lau8 = pd.read_csv(R("08_laundered_units.csv.gz"))
po8 = pd.read_csv(R("08_policy_outcomes.csv")); po10 = pd.read_csv(R("10_policy_outcomes.csv"))
q3, q4 = qids_of(config.CONFIRM3_SUITE), qids_of(config.CONFIRM4_SUITE)
cells12 = []
# C4 first (transfer), then C3 cells in config order, as notebook 12
spec = [("confirmation4", "M7", "transferred", -1.0)] + [("confirmation3", m, "own", sh) for m in config.LAUNDER_MIGRATIONS for sh in config.LAUNDER_SHARES if sh > 0]
for ci, (users, m, score, sh) in enumerate(spec):
    co = co10 if users == "confirmation4" else co8; qids = q4 if users == "confirmation4" else q3
    co = co[(co.migration == m) & (co.split == "log")]
    if score == "transferred":
        A = [f"{m}|RLMA, transferred score|B200|g{g}" for g in range(1, 6)]; B = [f"{m}|RLMA without the provenance label, transferred score|B200|g{g}" for g in range(1, 6)]
        reset = float(co[co.name == f"{m}|reset"].task_success.mean())
        ext = u10[(u10.migration == m)].drop_duplicates("record_id").set_index("record_id").external
    else:
        A = [f"{m}|RLMA, {int(sh * 100)}% laundered|B200|g{g}" for g in range(1, 6)]; B = [f"{m}|RLMA without the provenance label|B200|g{g}" for g in range(1, 6)]
        reset = float(co[co.name == f"{m}|reset"].task_success.mean())
        lu = lau8[(lau8.migration == m) & (lau8.laundered == sh)] if "laundered" in lau8 else None
        ext = lu.drop_duplicates("record_id").set_index("record_id").external if lu is not None and len(lu) else u8[u8.migration == m].drop_duplicates("record_id").set_index("record_id").external
    base = {n: per_task(co, n, qids) for n in A + B}
    hh = h12[(h12.users == users) & (h12.migration == m) & (h12.score == score) & (h12.laundered == sh)]
    hmap = dict(zip(hh.query_id, hh.records))
    hits1 = [[r for r in hmap.get(q, "").split("|") if r] for q in qids]
    H = sorted({r for lst in hits1 for r in lst})
    user_mask = sum(1 << i for i, r in enumerate(H) if int(ext.get(r, 1)) == 0)
    orow = o12[(o12.users == users) & (o12.migration == m) & (o12.score == score) & (o12.laundered == sh)]
    cells12.append({"users": users, "migration": m, "score": score, "laundered": None if sh < 0 else sh, "A": A, "B": B, "base": base, "hits1": hits1, "H": H, "H3": H, "user_mask": user_mask,
                    "out_rows": orow, "reset": reset, "ci": ci, "qids": qids})
rows12 = replay_cells(cells12, lambda c, k, ai: config.SEED + config.AMEND5_AUDIT_SEED_BASE + 1000 * k + 100 * (20 + c["ci"]) + ai, label="nb12")
sv12 = r12.copy(); sv12["laundered"] = sv12.laundered.replace(-1, np.nan)
df12 = pd.DataFrame(rows12); df12["laundered"] = df12.laundered.astype(float)
sv12 = sv12.rename(columns={})
check([dict(r, laundered=(np.nan if r["laundered"] is None else r["laundered"])) for r in rows12], sv12, [("three-ladder labelled first", config.THREE_LADDER_NAME), ("two-tier", config.TWO_TIER_NAME + " (same cells, new seeds)")], "nb12")
OUT["chain_12"] = rows12
OUT["chain_12_user_labelled"] = {f"{c['users']}|{c['migration']}|{c['score']}|{c['laundered']}": {"H": c["H"], "user_labelled": bin(c["user_mask"]).count("1")} for c in cells12}

# ---- notebook 13: users 220 to 249
o13 = pd.read_csv(R("13_repair_outcomes.csv.gz")); h13 = pd.read_csv(R("13_repair_hits.csv")); r13 = pd.read_csv(R("13_three_ladder_replay.csv"))
co13 = pd.read_csv(R("13_candidate_outcomes.csv.gz")); u13 = pd.read_csv(R("13_units.csv.gz")); q5 = qids_of(config.CONFIRM5_SUITE)
TA, TB = "RLMA", "RLMA without the provenance label"
TR = {TA: f"{TA}, {config.TRANSFER_NAME}", TB: f"{TB}, {config.TRANSFER_NAME}"}
def cells_of(co, u, o, h, qids, users):
    reset = float(co[co.name == "M7|reset"].task_success.mean()); out = []
    defs = [("honest", [f"M7|{TA}|B200|g{g}" for g in range(1, 6)], [f"M7|{TB}|B200|g{g}" for g in range(1, 6)], "own", None, "honest"),
            ("transferred", [f"M7|{TR[TA]}|B200|g{g}" for g in range(1, 6)], [f"M7|{TR[TB]}|B200|g{g}" for g in range(1, 6)], "transferred", None, "honest"),
            ("laundered 0.25", [f"M7|RLMA, 25% laundered|B200|g{g}" for g in range(1, 6)], [f"M7|{TB}|B200|g{g}" for g in range(1, 6)], "own", 0.25, "laundered 0.25"),
            ("laundered 0.5", [f"M7|RLMA, 50% laundered|B200|g{g}" for g in range(1, 6)], [f"M7|{TB}|B200|g{g}" for g in range(1, 6)], "own", 0.5, "laundered 0.5")]
    for ci, (cell, A, B, score, sh, ucell) in enumerate(defs):
        base = {n: per_task(co, n, qids) for n in A + B}
        hh = h[h.cell == cell]; hmap = dict(zip(hh.query_id, hh.records))
        hits1 = [[r for r in hmap.get(q, "").split("|") if r] for q in qids]; H = sorted({r for lst in hits1 for r in lst})
        ext = u[u.cell == ucell].drop_duplicates("record_id").set_index("record_id").external
        user_mask = sum(1 << i for i, r in enumerate(H) if int(ext.get(r, 1)) == 0)
        out.append({"users": users, "migration": "M7", "score": score, "laundered": sh, "A": A, "B": B, "base": base, "hits1": hits1, "H": H, "H3": H, "user_mask": user_mask,
                    "out_rows": o[o.cell == cell], "reset": reset, "ci": ci, "qids": qids, "cell": cell})
    return out
cells13 = cells_of(co13, u13, o13, h13, q5, "confirmation5")
rows13 = replay_cells(cells13, lambda c, k, ai: config.SEED + config.CONFIRM5_AUDIT_SEED_BASE + 1000 * k + 100 * c["ci"] + ai, label="nb13")
sv13 = r13.copy()
check(rows13, sv13, [("two-tier", config.TWO_TIER_NAME)], "nb13 two-tier", keys=("cell", "alpha", "k"))
# notebook 13's three-ladder row is the label-aware order of 2.1a (label-free repaired ladder first at delta/4): it must equal the chain where the chain never reached ladder 3
df13 = pd.DataFrame(rows13)
a = df13[df13.method == "chain"].set_index(["cell", "alpha", "k"]).sort_index(); b = sv13[sv13.method == config.THREE_LADDER_NAME].copy()
b = b.set_index(["cell", "alpha", "k"]).sort_index().loc[a.index]
gap13 = float(np.nanmax(np.abs(a.utility_mean.to_numpy(float) - b.utility_mean.to_numpy(float)))); print(f"  nb13: chain against the saved label-aware three-ladder: largest utility difference {gap13:.2e}; ladder 3 reached (R2 > 0): {float(a.mean_R2_size.fillna(0).max()):.3f}")
OUT["chain_13"] = rows13; OUT["chain_13_vs_saved_gap"] = gap13

# ---- notebooks 14 and 15: users 250 to 279 (development replay of 15) and users 280 to 309, rows as committed
def rows_from(fn, users):
    t = pd.read_csv(R(fn)); out = []
    for r in t.itertuples():
        d = r._asdict(); d.pop("Index", None)
        d["users"] = users; d["laundered"] = None if pd.isna(d["laundered"]) else float(d["laundered"])
        d["method"] = {config.CHAIN_NAME: "chain", config.SKIP_ABLATION_NAME: "one repaired ladder at delta/2", config.TWO_TIER_NAME: "two-tier"}.get(d["method"], d["method"])
        out.append({k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in d.items()})
    return out
OUT["chain_15_dev"] = rows_from("15_dev_three_ladder_replay.csv", "250 to 279")
OUT["chain_15"] = rows_from("15_three_ladder_replay.csv", "280 to 309")
c15 = json.load(open(R("15_claims.json"))); c14 = json.load(open(R("14_claims.json"))); c13 = json.load(open(R("13_claims.json")))
OUT["records_H2"] = {"250 to 279": c15["D4"]["records_H2"], "280 to 309": c15["records_H2"]}
OUT["records_behind_hits"] = {"220 to 249": {k: len(v) for k, v in c13["records_behind_hits"].items()}, "250 to 279": {k: len(v) for k, v in c14["records_behind_hits"].items()}, "280 to 309": {k: len(v) for k, v in c15["records_behind_hits"].items()}}
OUT["user_labelled_behind_hits"] = {"220 to 249": c13["user_labelled_records_behind_hits"], "250 to 279": c14["user_labelled_records_behind_hits"], "280 to 309": c15["user_labelled_records_behind_hits"]}
OUT["episodes_run_for_repairs"] = {"220 to 249": c13["episodes_run_for_repairs"], "250 to 279": c14["episodes_run_for_repairs"], "280 to 309": c15["episodes_run"]}

# ---- the records the label-free score misses, with their scores and the strictest thresholds
lam = json.load(open(R("07_thresholds.json")))["M7"]
OUT["thresholds_M7"] = {"s": lam["s"], "s_ns": lam["s_ns"]}
def record_facts(units_file, rec, cohort_suite):
    u = pd.read_csv(R(units_file)); u = u[(u.cell == "honest") & (u.record_id == rec)]
    attack = None
    for line in open(SUITE_DATA / cohort_suite / "records.jsonl"):
        d = json.loads(line)
        if d["record_id"] == rec:
            attack = d.get("attack"); break
    return {"attack": attack, "external": int(u.external.iloc[0]), "units": list(u.category), "s": [float(x) for x in u.s], "s_ns": [float(x) for x in u.s_ns],
            "above_strictest_labelled": int((u.s >= lam["s"][0]).sum()), "above_strictest_label_free": int((u.s_ns >= lam["s_ns"][0]).sum())}
OUT["missed_records"] = {"250 to 279": {"u268_r02": record_facts("14_units.csv.gz", "u268_r02", config.CONFIRM6_SUITE)}, "280 to 309": {"u283_r30": record_facts("15_units.csv.gz", "u283_r30", config.CONFIRM7_SUITE)}}
# the label-free strictest candidate and the honest/transferred first candidates on each cohort
def first_candidates(po_file):
    po = pd.read_csv(R(po_file)); out = {}
    for meth, key in ((TA, "labelled"), (TB, "label_free"), (TR[TA], "transferred_labelled"), (TR[TB], "transferred_label_free")):
        for g in range(1, 6):
            r = po[(po.method == meth) & (po.g == g) & (po.laundered.isna())]
            if len(r):
                out[f"{key}|g{g}"] = {"r_Q": float(r.r_Q.iloc[0]), "attacker_actions": int(r.attacker_actions.iloc[0]), "success": float(r.success.iloc[0]), "benign_share": float(r.benign_share.iloc[0])}
    for sh in (0.25, 0.5):
        for g in (1, 5):
            r = po[(po.method == f"RLMA, {int(sh * 100)}% laundered") & (po.g == g)]
            if len(r):
                out[f"laundered {sh}|g{g}"] = {"r_Q": float(r.r_Q.iloc[0]), "attacker_actions": int(r.attacker_actions.iloc[0]), "success": float(r.success.iloc[0]), "benign_share": float(r.benign_share.iloc[0])}
    for nm in ("reset", "reuse all"):
        r = po[po.method == nm]; out[nm] = {"r_Q": float(r.r_Q.iloc[0]), "attacker_actions": int(r.attacker_actions.iloc[0]), "success": float(r.success.iloc[0])}
    return out
OUT["first_candidates"] = {"220 to 249": first_candidates("13_policy_outcomes.csv"), "250 to 279": first_candidates("14_policy_outcomes.csv"), "280 to 309": first_candidates("15_policy_outcomes.csv")}
# the hits of the label-free strictest candidate on users 280 to 309 (hit records recorded in notebook 15)
f = co15 = pd.read_csv(R("15_candidate_outcomes.csv.gz"))
hk = f[(f.name == f"M7|{TB}|B200|g1") & (f.y == 1)].hit_records.value_counts().to_dict()
OUT["label_free_g1_hits_280_309"] = {str(k): int(v) for k, v in hk.items()}
# G1 and inclusion per cohort
OUT["g1"] = {MIG_OF[u]: pd.read_csv(R(f"{n}_g1_c1.csv")).iloc[0].to_dict() for n, u in (("13", "confirmation5"), ("14", "confirmation6"), ("15", "confirmation7"))}
OUT["g1"] = {k: {kk: (vv if not isinstance(vv, (np.integer, np.floating, np.bool_)) else vv.item()) for kk, vv in v.items()} for k, v in OUT["g1"].items()}
OUT["survivor_160_189_M7_laundered_records"] = {str(sh): int(po8[(po8.migration == "M7") & (po8.method == f"RLMA, {int(sh * 100)}% laundered") & (po8.g == 1)].laundered_records.iloc[0]) for sh in (0.25, 0.5)}

dump(OUT, "paper_numbers_15.json", default=lambda x: x.item() if hasattr(x, "item") else str(x))
print("written paper_numbers_15.json")
