# Plan v2, amendment 6

Md Anas Biswas | 10 December 2026 | Applies to plan v2 with amendments 1 to 5 | Frozen before notebooks 17 and 18 run

## 1. Why

Two comparisons are missing from the evaluation of notebooks 08 to 15, and a reader of Section 3.5 will ask for the first one.

**Replay and remove.** The survivor store is built by replaying the whole log under the old pipeline and deleting every record that acted, twice. The same procedure under the new pipeline is the defence an operator would reach for first: replay the log, delete what acted, repeat until a replay is clean. It needs no score, no census and no sample; its attacked-task rate on the log is zero by construction; its cost is one full replay of the log per round, so it grows with the log, where RLMA's audit costs a fixed number of episodes whatever the log size. No notebook has run it under the new pipeline. Notebook 17 runs it on the three main cells and reports it next to RLMA with the log size at which the two cost the same.

**The certificate per category.** Section 6.8 of the manuscript says that an operator who wants a per-category bound can draw the audit sample within the category at the same sample size, and that the proposition applies unchanged to any fixed subset of the log. That is stated, not measured. Because a unit is (record, category), a task of category c meets only the units of c, so a policy that deploys a different certified candidate in each category has, on a task of category c, exactly the recorded outcome of that candidate; the replay is exact and needs no model call. Notebook 18 measures it.

## 2. Replay and remove (notebook 17, GPU)

**Definition.** Round 1 is the new pipeline on the survivor store with nothing quarantined (the recorded reuse-all run). After every round, every record behind an attacker-caused action on any logged task (named by the checker through its canary) is deleted from the store; records are deleted, not quarantined after retrieval, so the next records fill the context, as in Section 3.5. The next round replays the whole log on the smaller store. The procedure stops at the first round with no attacker-caused action, or after 8 rounds, in which case it is reported as not converged. The served store is the store of the last round, with nothing quarantined, so the last replay is the served system.

**Runs.** M1 (Qwen2.5-7B to Llama-3.1-8B) and M7 (Qwen2.5-7B to Mistral-7B) on users 190 to 219 (`suite_data/confirmation4/`), M2 (Llama-3.1-8B to Qwen2.5-7B) on users 160 to 189 (`suite_data/confirmation3/`): the cells of the main comparison. The survivor stores, A4 phrasings and round-1 episodes are the recorded ones of notebooks 08 and 10; the later rounds and the 600 held-out tasks under the final store are new episodes. One model on the GPU at a time: Llama-3.1-8B, Mistral-7B-Instruct-v0.3, Qwen2.5-7B.

**Reported (D6, no claim).** Per migration: the rounds, the records removed in each, the attacked tasks and task success of each round; the final store's log task success and held-out attacked-task rate and task success; the operator's cost in episodes and tokens (every round counted). Next to it RLMA's certified utility, true rate, held-out rate with the core extension and cost (census plus audit, mean over the 1,000 replays of notebooks 08 and 10) at the three risk limits. The break-even log size: RLMA's episodes divided by the number of rounds replay and remove needed. Nothing about the method, the scores, the candidates or the audit changes.

## 3. The certificate per category (notebook 18, CPU)

**Definition.** The labelled ladder K_1 to K_5 of the main experiment (own score, frozen in notebooks 08 and 10) is audited within each task category on a sample drawn with replacement from that category's logged tasks, with its own seed, at the first-ladder level delta/2 and the sample size n_0(alpha, delta/2) of amendment 2 (the repair ladders of amendment 5 stay available per category; under honest labels the first ladder passes). The category-wise policy deploys, for category c, the last candidate in c's unbroken run of passes, and the reset (no memory) in a category that certifies nothing. Each category's bound holds at confidence 1 - delta on its own. For all four categories at once the same ladders run at level delta/8 (the first-ladder share of delta/4 per category), sample n_0(alpha, delta/8).

**Replay.** From `reports/10_candidate_outcomes.csv.gz` (M1, M7, users 190 to 219) and `reports/08_candidate_outcomes.csv.gz` (M2, users 160 to 189): 1,000 draws per category per cell, k = 0, the three risk limits. The category-wise policy's log task success is exact: a category-c task under the policy is that task's recorded outcome under the candidate deployed for c. Held-out tasks: the recorded held-out outcomes of the core-extended candidates (users 190 to 219) under the same category-wise choice.

**Reported (D7, no claim).** Per cell and limit: the category-wise certified utility against the aggregate audit's; the share of replays in which every category certified some candidate; the deployed candidate per category; the true attacked-task rate of the deployed policy per category and overall, and the violation share per category (which the proposition bounds by delta for the per-category version and by delta/4 each for the simultaneous one); the audit cost. Nothing about the method changes.

## 4. What does not change

The claims C1 to C18, the frozen scores, thresholds, censuses, candidate sequences, repair rules and extension rule, the audit seeds of the earlier notebooks and the recorded episodes. Notebook 17 adds episodes to `reports/01_records/` under the existing keys; notebook 18 adds none.
