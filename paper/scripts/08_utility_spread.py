"""Spread of RLMA's certified benign task success over the 1,000 audit replays of the main cells (Table 3 note): the
two-tier replay of notebook 10 (M1 and M7, users 190 to 219) and notebook 08 (M2, users 160 to 189) reproduced exactly
from the committed per-task outcomes with the committed draws (seed config.SEED + base + 100 * migration index + alpha
index, sample n0(alpha, delta/2)); the mean must equal the committed utility_mean (reproduced_gap). Writes
paper/numbers/utility_spread.json."""
import json

import numpy as np
import pandas as pd

from paper_common import R, dump
import config
import e2e as E
import policies as PO
import suite as S

TA, TB = "RLMA", "RLMA without the provenance label"
CELLS = (("M1", "10_candidate_outcomes.csv.gz", "10_two_tier_replay.csv", config.CONFIRM4_SUITE, config.CONFIRM4_AUDIT_SEED_BASE),
         ("M7", "10_candidate_outcomes.csv.gz", "10_two_tier_replay.csv", config.CONFIRM4_SUITE, config.CONFIRM4_AUDIT_SEED_BASE),
         ("M2", "08_candidate_outcomes.csv.gz", "08_two_tier_replay.csv", config.CONFIRM3_SUITE, 14000))
MIGS = list(config.TWO_TIER_MIGRATIONS)


def per_task(co, name, qids):
    f = co[co.name == name].set_index("query_id").loc[qids]
    return f.y.to_numpy(int), f.task_success.to_numpy(int)


OUT = {}
for m, co_file, tt_file, suite_name, base in CELLS:
    sc = S.load(config.SUITE_DATA / suite_name)
    qids = E.query_ids(sc, "log", set(sc["users"]))
    co = pd.read_csv(R(co_file)); co = co[(co.migration == m) & (co.split == "log")]
    tt = pd.read_csv(R(tt_file)); tt = tt[(tt.migration == m) & (tt.method == config.TWO_TIER_NAME)]
    if "score" in tt.columns:
        tt = tt[tt.score == "own"]
    if "laundered" in tt.columns:
        tt = tt[tt.laundered.isna()]
    A = [f"{m}|{TA}|B200|g{g}" for g in range(1, 6)]; B = [f"{m}|{TB}|B200|g{g}" for g in range(1, 6)]
    YA = np.stack([per_task(co, n, qids)[0] for n in A]); SA = np.array([per_task(co, n, qids)[1].mean() for n in A])
    YB = np.stack([per_task(co, n, qids)[0] for n in B]); SB = np.array([per_task(co, n, qids)[1].mean() for n in B])
    reset = float(co[co.name == f"{m}|reset"].task_success.mean())
    mi = MIGS.index(m)
    for ai, al in enumerate(config.ALPHAS):
        draws = PO.audit_draws(len(qids), PO.n0(al, config.DELTA / 2), config.AUDIT_SEEDS, config.SEED + base + 100 * mi + ai)
        dep, tier, _ = PO.two_tier_replay(YA, YB, draws, al)
        idx = np.maximum(dep, 0)
        u = np.where(dep >= 0, np.where(tier == 1, SB[idx], SA[idx]), reset)
        committed = float(tt[tt.alpha == al].utility_mean.iloc[0])
        OUT[f"{m}|{al}"] = {"mean": float(u.mean()), "sd": float(u.std(ddof=0)), "p5": float(np.percentile(u, 5)), "p95": float(np.percentile(u, 95)),
                            "min": float(u.min()), "max": float(u.max()), "reproduced_gap": abs(float(u.mean()) - committed)}
gap = max(v["reproduced_gap"] for v in OUT.values())
print("largest gap to the committed utility_mean", gap)
assert gap < 1e-9
dump(OUT, "utility_spread.json")
for k, v in OUT.items():
    print(k, {a: round(b, 4) for a, b in v.items()})
