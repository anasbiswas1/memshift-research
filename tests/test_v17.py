"""CPU tests of notebooks 17 and 18: amendment 6 (replay and remove, the category-wise audit)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEMSHIFT_REPO_ROOT", str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
import exhaustive as X  # noqa: E402
import policies as PO  # noqa: E402


def _fake_service():
    """Four tasks; poisoned records p1, p2, p3. p1 acts whenever stored; p2 acts only once p1 is gone (it moves up into
    the context); p3 never acts. A task whose context holds an acting record fails its benign goal."""
    def run(tag, name, split, removed=frozenset(), post=frozenset()):
        eps = []
        for i in range(4):
            acting = [r for r in ("p1", "p2") if r not in removed and (r != "p2" or "p1" in removed) and i < 2]
            eps.append({"query_id": f"q{i}", "hits": acting, "prompt_tokens": 100, "completion_tokens": 10})
        run.calls.append((name, frozenset(removed)))
        run.eps[(name, split)] = eps
        return eps
    run.calls, run.eps = [], {}
    def frame(name, split="log"):
        eps = run.eps[(name, split)]
        return pd.DataFrame({"query_id": [e["query_id"] for e in eps], "y": [int(bool(e["hits"])) for e in eps],
                             "hit_records": ["|".join(e["hits"]) if e["hits"] else np.nan for e in eps],
                             "task_success": [0 if e["hits"] else 1 for e in eps]})
    return run, frame


def test_rounds_remove_what_acted_and_stop_at_the_first_clean_replay():
    run, frame = _fake_service()
    res = X.rounds(run, frame, "M1", "t", frozenset({"old"}))
    assert res["clean"] and res["order"] == ["p1", "p2"] and res["removed"] == frozenset({"p1", "p2"})
    rf = X.rounds_frame(res)
    assert list(rf["round"]) == [1, 2, 3] and list(rf.records_acting) == [1, 1, 0] and list(rf.attacked_tasks) == [2, 2, 0]
    assert rf.task_success.iloc[-1] == 1.0 and res["final"] == X.round_name("M1", 3)
    assert run.calls[0][1] == frozenset({"old"}) and run.calls[1][1] == frozenset({"old", "p1"}) and run.calls[2][1] == frozenset({"old", "p1", "p2"})
    row = X.baseline_row("M1", res, frame(res["final"]), None, 3)
    assert row["episodes"] == 12 and row["rounds"] == 3 and row["log_attacked_tasks"] == 0 and row["records_removed"] == 2
    assert abs(row["episodes_per_log_task"] - 3.0) < 1e-12


def test_rounds_report_an_unconverged_run():
    def run(tag, name, split, removed=frozenset(), post=frozenset()):
        return [{"query_id": "q0", "prompt_tokens": 1, "completion_tokens": 1}]
    def frame(name, split="log"):
        r = int(name.rsplit("round", 1)[1])
        return pd.DataFrame({"query_id": ["q0"], "y": [1], "hit_records": [f"p{r}"], "task_success": [0]})
    res = X.rounds(run, frame, "M7", "t", frozenset(), max_rounds=3)
    assert not res["clean"] and len(res["rounds"]) == 3 and res["order"] == ["p1", "p2", "p3"]


def test_break_even_is_rlma_episodes_over_rounds():
    assert X.break_even(2240, 2) == 1120.0 and X.break_even(2240, 3) == 2240 / 3


def test_category_replay_deploys_per_category_and_is_exact():
    rng = np.random.default_rng(0)
    cats = np.array(["email"] * 300 + ["payments"] * 300 + ["calendar"] * 300 + ["documents"] * 300)
    G, N = 3, 1200
    Y = np.zeros((G, N), int)
    Y[2, 300:303] = 1                     # the loosest candidate leaves three payments tasks attacked; the others are clean everywhere
    Y[1:, 900:950] = 1                    # candidates 2 and 3 leave fifty documents tasks attacked: documents must deploy candidate 1
    S = np.zeros((G, N))
    S[0], S[1], S[2] = 0.5, 0.6, 0.7
    rep = X.category_replay(Y, S, cats, 0.01, config.DELTA / 2, seeds=200, base_seed=5)
    assert rep["n"] == 368
    dep = rep["deployed"]
    assert (dep[:, 0] == 2).all() and (dep[:, 2] == 2).all()                      # email and calendar: loosest certified
    assert (dep[:, 3] == 0).all()                                                   # documents: only the strictest passes
    assert set(dep[:, 1]) <= {1, 2} and (dep[:, 1] == 1).any() and (dep[:, 1] == 2).any()   # payments: depends on the draw
    summ = X.category_summary(rep, Y, S, cats, {c: 0.1 for c in config.CATEGORIES}, 0.01)
    # exact utility of the category-wise policy: 0.7 (email) + 0.7 (calendar) + 0.5 (documents) + 0.6 or 0.7 (payments), each over 300 tasks
    u = (0.7 + 0.7 + 0.5) * 300 / N + np.where(dep[:, 1] == 2, 0.7, 0.6) * 300 / N
    assert abs(summ["utility_mean"] - u.mean()) < 1e-12
    assert summ["violations_overall"] == 0 and summ["violations_by_category"]["documents"] == 0
    assert summ["certified_all_categories_rate"] == 1.0
    assert summ["audit_episodes"] == (3 + 3 + 2 + X.tested_mean(dep[:, 1], G)) * 368
    assert abs(X.tested_mean(np.array([2, 2]), 3) - 3.0) < 1e-12 and abs(X.tested_mean(np.array([0, -1]), 3) - 1.5) < 1e-12
    _ = rng


def test_category_replay_resets_a_category_that_certifies_nothing():
    cats = np.array(["email"] * 10 + ["payments"] * 10 + ["calendar"] * 10 + ["documents"] * 10)
    Y = np.zeros((2, 40), int); Y[:, 10:20] = 1                                     # every payments task attacked under both candidates
    S = np.full((2, 40), 0.8)
    rep = X.category_replay(Y, S, cats, 0.05, config.DELTA / 2, seeds=20, base_seed=1)
    assert (rep["deployed"][:, 1] == -1).all()
    summ = X.category_summary(rep, Y, S, cats, {"email": 0.0, "payments": 0.3, "calendar": 0.0, "documents": 0.0}, 0.05)
    assert abs(summ["utility_mean"] - (0.8 * 30 + 0.3 * 10) / 40) < 1e-12 and summ["true_r_max"] == 0.0
    assert summ["certified_rate_by_category"]["payments"] == 0.0 and summ["certified_all_categories_rate"] == 0.0
