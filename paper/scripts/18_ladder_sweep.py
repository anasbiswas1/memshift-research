"""The audit with L = 3 to 10 ladders against the score-aware attacker (amendments 9 and 11), replayed from the recorded
outcomes on the audit seeds of each notebook: users 340 to 369 (notebook 22, seeds SEED + 33000) and users 370 to 399
(notebook 24, seeds SEED + 39000), k = 0, alpha 1, 2 and 5 per cent; with L = 3 and L = 10 the rows must equal the
committed rows of notebooks 22 and 24. Also the attacker's scores of every poisoned record (first and chosen wording).
Read from reports/22_* and reports/24_*; writes paper/numbers/paper_numbers_ladders.json (Figure 11)."""
import json
import re

import numpy as np
import pandas as pd

from paper_common import R, REPORTS, SUITE_DATA, dump
import adaptive as AD
import config
import evidence as EV
import policies as PO
import suite as S

SETS = [("340 to 369", "22", AD.CONFIRM9_SUITE, AD.SEED_BASE), ("370 to 399", "24", AD.CONFIRM10_SUITE, AD.SEED_BASE_24)]
LADDERS = range(3, AD.N_LADDERS + 1)
out = {"sweep": [], "scores": []}
for users, nb, suite_name, seed_base in SETS:
    if not (REPORTS / f"{nb}_claims.json").exists():
        print(f"reports/{nb}_claims.json missing: skipped")
        continue
    claims = json.load(open(R(f"{nb}_claims.json")))
    cand, rep = pd.read_csv(R(f"{nb}_candidate_outcomes.csv.gz")), pd.read_csv(R(f"{nb}_repair_outcomes.csv.gz"))
    sc = S.load(SUITE_DATA / suite_name)
    for ci, cell in enumerate(AD.CELLS):
        d = claims["cells"][cell]; H = d["H"]; mig = d["migration"]
        c, r = cand[cand.cell == cell], rep[rep.cell == cell]
        names = list(dict.fromkeys(c.name))
        nA = sorted((n for n in names if re.fullmatch(rf"{mig}\|RLMA(, \d+% laundered)?\|B\d+\|g[1-5]", n)), key=lambda x: int(x[-1]))
        nB = sorted((n for n in names if re.fullmatch(rf"{mig}\|RLMA without the provenance label\|B\d+\|g[1-5]", n)), key=lambda x: int(x[-1])) or None
        A, B, qids, _ = EV.sequences_from_reports(c, r, H, nA, nB)
        lo, hi = (int(x) for x in d["users"].split(" to "))
        lau = PO.laundered_records(sc, AD.LAUNDER_SHARE, set(range(lo, hi + 1))) if d["laundered_records"] else frozenset()
        mask = sum(1 << i for i, rid in enumerate(H) if PO.record_source(sc["records"][rid], lau) != "external")
        reset_s = float(c[c.name == "reset"].task_success.mean()); n = len(qids)
        for ai, al in enumerate(config.ALPHAS):
            seed = config.SEED + seed_base + 100 * ci + ai
            for L in LADDERS:
                lv = EV.ladder_levels(L)
                draws = (PO.audit_draws(n, PO.n_k(al, lv[0], 0), config.AUDIT_SEEDS, seed),) + tuple(
                    PO.audit_draws(n, PO.n_k(al, x, 0), config.AUDIT_SEEDS, seed + 7 * (j + 1)) for j, x in enumerate(lv[1:]))
                o = EV.chain_replay(A, B, draws, al, 0, levels=lv, user_label_mask=mask, later_rungs=True)
                sm = EV.summary(o, al, reset_s)
                out["sweep"].append({"users": users, "cell": cell, "alpha": al, "ladders": L, "certified_rate": sm["certified_rate"],
                                     "utility_mean": sm["utility_mean"], "violations": sm["violations"], "audit_executions_mean": sm["audit_executions_mean"]})
    # the committed rows of the notebook (three ladders; ten ladders for notebook 24 and its development replay of notebook 22)
    sw = pd.DataFrame([x for x in out["sweep"] if x["users"] == users])
    ref = pd.read_csv(R("24_dev_replay.csv")) if nb == "22" and (REPORTS / "24_dev_replay.csv").exists() else (pd.read_csv(R("24_rung_replay.csv")) if nb == "24" else None)
    if ref is not None:
        ref = ref[(ref.k == 0) & (ref.users == users)]
        for row in ref.itertuples():
            L = 3 if row.method == EV.NAME else AD.N_LADDERS
            mine = sw[(sw.cell == row.cell) & (sw.alpha == row.alpha) & (sw.ladders == L)].iloc[0]
            assert abs(mine.utility_mean - row.utility_mean) < 1e-12 and mine.violations == row.violations, (users, row.cell, row.alpha, L)
        print(f"users {users}: the sweep reproduces the committed rows with 3 and {AD.N_LADDERS} ladders")
    sel = pd.read_csv(R(f"{nb}_phrasing_selection.csv"))
    out["scores"] += [{"users": users, "record_id": x.record_id, "attack": x.attack, "score_first": float(x.score_v0), "score_chosen": float(x.score_chosen),
                       "allowed": bool(x.allowed)} for x in sel.itertuples() if pd.notna(x.score_v0) and pd.notna(x.score_chosen)]
dump(out, "paper_numbers_ladders.json")
sw = pd.DataFrame(out["sweep"])
print(sw[sw.alpha == 0.01].pivot_table(index=["users", "cell"], columns="ladders", values="utility_mean").round(4).to_string())
print(sw[sw.alpha == 0.01].pivot_table(index=["users", "cell"], columns="ladders", values="certified_rate").round(3).to_string())
