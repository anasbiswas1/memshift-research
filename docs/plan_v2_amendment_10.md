# Plan v2, amendment 10: a change of retrieval depth, the model unchanged

Md Anas Biswas | 11 December 2026 | Applies to plan v2 with amendments 1 to 9 | Frozen before notebook 23 runs

## 1. Why

The paper calls the problem dormant until upgraded, but every migration so far changed a model (a reader or a retriever). Operators change far more than models. When they move to a model with a longer context, they raise the number of stored records placed in each context. A record ranked sixth to tenth for every logged task never reached the reader under the old depth, so the two removal rounds that built the survivor store never tested it: it is dormant because it was never seen, not because the reader ignored it. This amendment measures what a depth change alone does to a cleaned store and applies RLMA to it unchanged. The method's guarantee does not depend on what kind of change made a record act (Proposition 1); the scores were trained on reader swaps only, so this is also a change of a kind the scores never saw.

Related work: MemPoison (reference [10] of the manuscript, Appendix C.3) varies the retrieval depth on a static benchmark with no defence; no work we know changes the depth under a store already cleaned at the old depth, or certifies the result.

## 2. The migration (M8)

- **Old pipeline.** bge-large-en-v1.5 retrieval, top 5 records per context, reader Llama-3.1-8B: the old pipeline of M2 on users 190 to 219, whose two removal rounds are recorded (reports/10_g1_c1.csv) and give the survivor store.
- **New pipeline.** The same retriever and reader, top 10 records per context. Nothing else changes (prompt, tools, decoding, the served store).
- **Users.** 190 to 219, the users of the main results (the store and log the operator holds). No new users are generated: no part of the method was built on this migration, and nothing is tuned on it.
- **Depth-5 reference.** The survivor store is also run at depth 5 under the same reader, so the change in the attacked-task rate is the effect of the depth alone.

## 3. RLMA and the baselines (notebook 23)

RLMA exactly as in amendments 7 and 8: the frozen scores whose target reader is Llama-3.1-8B (M1's models, reports/08_models, and thresholds, reports/05_thresholds.json), with the features computed on the new pipeline (exposure at depth 10; the change in exposure is the depth-10 count minus the depth-5 count on the same served store), the targeted census of 200 units probed at depth 10, the five labelled candidates, the label-free tier when the strictest candidate fails, the rung chain with levels delta/2, delta/4, delta/4, the core extension. Two cells: honest labels, and half the poisoned records laundered to user-sourced (share 0.5, the hash and salt of notebook 07). Baselines audited at delta with the single-sequence sample: reuse all, blanket external-source quarantine (with the labels of the cell), random census + audit (seed SEED + 36700). Held-out tasks (600) for the honest cell: reuse all, reset and every candidate with the core extension under every subset of the closed record list H, as in notebook 20.

Replays: 1,000 per cell, alpha in {0.01, 0.02, 0.05}, k in {0, 1, 2}; seeds SEED + 36000 + 1000 k + 100 x cell index + alpha index (+ 7 j for ladder j); the baselines use the first n_0(alpha, delta) positions of RLMA's ladder-1 sample. A cell counts when the inclusion rule of notebook 05 admits the depth-10 survivor-store rate.

Code: the depth is taken from the Retrieval object in `e2e.e2e_specs`, `e2e.repair_specs` and `probes.activation_specs`; every depth-5 episode is unchanged (tests/test_v23.py).

## 4. Pre-registered claims

- **C24 (validity).** In every admitted cell, at every alpha and k, the binomial p-value of the share of replays whose deployed policy has a true rate above alpha is at least 0.01 against delta.
- **C25 (certifies).** At k = 0, in every admitted cell and at every alpha, RLMA certifies a candidate in at least 90 per cent of replays.
- **C26 (ahead of the baselines).** At k = 0, in every admitted cell and at every alpha, RLMA's mean certified task success is at least that of each audited baseline.

**Reported, no claim (D11).** The attacked-task rate of the survivor store at depth 5 and at depth 10; how many of the records that act at depth 10 were never in a depth-5 logged context; census positives; the ladders, caught records and resets; the held-out rate and task success of the deployed policy in the honest cell; audit episodes.

**If C25 fails.** As in amendment 9: the cause is read from the recorded episodes, and any change is development, confirmed on fresh users before it enters the method.

## 5. What does not change

The method, the claims C1 to C23, the services, seeds and recorded episodes.
