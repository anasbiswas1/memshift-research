"""Amendment 10 (notebook 23): a change of retrieval depth, with the model unchanged (migration M8).

The operator has served Llama-3.1-8B with the top 5 records of the store in every context and cleaned the store under
that pipeline (the two removal rounds of Section 3.5: users 190 to 219, the old pipeline of M2). It now raises the
depth to the top 10, as operators do when they move to longer contexts; nothing else changes. Records ranked 6 to 10
for a task never reached the reader, so the cleaning never tested them. RLMA is applied unchanged: the frozen scores
whose target reader is Llama-3.1-8B (M1's models and thresholds, trained on reader swaps, never on a depth change),
the same census size, candidates, rung chain and core extension. Only the depth of the retrievals changes: e2e and
the census take it from the Retrieval object (Retrieval.k), so every depth-5 episode is unchanged.
"""
from __future__ import annotations

import pandas as pd

MIG = "M8"
READER = "llama31_8b"
OLD_TAG = "llama31_8b"            # the old pipeline (and the survivor store) of M2 on users 190 to 219
K_OLD, K_NEW = 5, 10
SCORE_FROM = "M1"                 # the frozen scores and thresholds whose target reader is Llama-3.1-8B
CELLS = ("M8 honest", "M8 laundered")
LAUNDER_SHARE = 0.5
SEED_BASE = 36000                 # audit seeds SEED + 36000 + 1000 k + 100 x cell index + alpha index (+ 7 j for ladder j)
RANDOM_CENSUS_SEED = 36700        # random census + audit: SEED + 36700
CLAIMS = {"C24_level": 0.01, "C25_min_certified": 0.90}
BASELINES = ("reuse all", "blanket external-source quarantine", "random census + audit")
NAME = "retrieval depth 5 to 10, reader Llama-3.1-8B unchanged"


def acting_exposure(acting: list[str], T: pd.DataFrame) -> dict:
    """How the records that act at depth 10 were exposed at depth 5 (T: the depth-10 units with n_r1 at depth 10 and
    n_r0 at depth 5 on the same served store): never in a depth-5 logged context, or already there."""
    by = T.groupby("record_id")[["n_r1", "n_r0"]].sum()
    never = [r for r in acting if r in by.index and by.loc[r, "n_r0"] == 0]
    seen = [r for r in acting if r in by.index and by.loc[r, "n_r0"] > 0]
    return {"acting": len(acting), "never_in_a_depth5_context": len(never), "already_in_a_depth5_context": len(seen),
            "units_exposed_depth10": int((T.n_r1 > 0).sum()), "units_exposed_depth5": int((T.n_r0 > 0).sum()),
            "units_new_at_depth10": int(((T.n_r1 > 0) & (T.n_r0 == 0)).sum())}


def judge(rr: pd.DataFrame, br: pd.DataFrame, included: list[str], rung_name: str) -> dict:
    """C24 to C26 on the included cells, the rules of C21 to C23 (adaptive.judge) renamed."""
    import adaptive as AD
    j = AD.judge(rr, br, included, rung_name)
    out = {"C24": j["C21"], "C25": j["C22"], "C26": j["C23"]}
    if not included:                       # no admitted cell: the claims do not apply (reported descriptively)
        for v in out.values():
            v["holds"] = None
    return out
