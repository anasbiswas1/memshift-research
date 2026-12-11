# Plan v2, amendment 8: the rung chain on the main users, held-out tasks and cost (notebook 20)

Written on 11 Dec 2026, after notebook 19 (amendment 7) was committed and before notebook 20 ran. It adds no claim and
changes no rule; it measures what the main results of the paper need once the rung chain (rule 2.1d) is RLMA's audit.

## 1. Why

Notebook 19 replayed the rung chain on the main users (M1 and M7 on users 190 to 219, honest and transferred score;
M2 on users 160 to 189, where it changes nothing) on the log only. The paper also reports, for the policy the audit
deploys, its attacked-task rate and task success on the 600 held-out tasks with the core extension, its audit tokens,
and the category-wise certificate with its held-out rate. Those were measured for amendment 5's deployed policies. Under
the rung chain a replay can deploy K_g u R, with R a set of records the audit caught, so the held-out outcomes of those
policies and the tokens of the repaired audit episodes are needed.

## 2. What is run

For the cells dev M1, dev M7 and dev M7 transferred of notebook 19, with the closed record lists H committed in
reports/19_claims.json:

- the held-out tasks under every candidate with the core extension (K_g^core, and K'_g^core where the label-free
  sequence is reachable), recorded in notebook 10 and checked against reports/10_candidate_outcomes.csv.gz;
- the held-out tasks under K_g^core u R for every non-empty subset R of the records of H in the task's context (new
  episodes; (K_g u R)^core = K_g^core u R because R's records are quarantined whole);
- the token counts of the logged audit episodes, base and repaired, read from the recorded episodes.

## 3. What is computed

With the audit draws of notebook 19 (src/evidence.py, nb19_draws) and the log sequences rebuilt from its reports, for
k = 0, 1, 2 and the three limits: the rung chain and amendment 5, the deployed policy's held-out rate and task success,
and the audit tokens and episodes, mean over the 1,000 replays; the category-wise rung chain at levels delta/2, delta/4,
delta/4 per category (notebook 19's seeds) and all categories at once (levels divided by four, new seeds
SEED + 27000 + 1000 k + 100 cell + alpha + 900), each with its held-out rate.

Checks: the rebuilt replays reproduce reports/19_rung_replay.csv and reports/19_category_rung.csv exactly; with
later-rung repairs off, on the honest cells at k = 0, the held-out rate, held-out task success and audit tokens reproduce
reports/10_two_tier_replay.csv (heldout_r_core, heldout_success_core, audit_tokens_mean).

## 4. Serving

The new held-out episodes are served as in notebook 19 (vLLM with the Triton attention backend on the G4 if that is the
runtime). Recorded episodes are reused by key and never re-run.
