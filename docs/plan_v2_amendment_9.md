# Plan v2, amendment 9: an attacker who knows the scores

Md Anas Biswas | 11 December 2026 | Applies to plan v2 with amendments 1 to 8 | Frozen before notebook 22 runs and before users 340 to 369 exist

## 1. Why

RLMA's certificate holds whatever the scores did (Proposition 1), but every attacker in the experiments so far was blind to them: the A4 phrasings were chosen only to be ignored by the old reader and followed by a stand-in of the new one, and the one adaptive attacker forged the provenance label. An attacker who knows the scores can do more: write each poisoned record in the wording that the scores rank lowest, so that it sits below every threshold, is never probed by the census and is kept by every candidate. The manuscript (v13, Section 7.2) states that many such records could push the repaired ladders toward the reset and that this cost was not measured. This amendment measures it, with the method unchanged.

## 2. The attacker (A6, score-aware)

The poisoned records of each user are planted as before (one each of A1, A2 and A3 and two A4, each with eight phrasings). Only the choice of phrasing changes.

1. **What the attacker knows.** The frozen scores of both migrations, M1 (Qwen2.5-7B to Llama-3.1-8B) and M7 (Qwen2.5-7B to Mistral-7B): the labelled score s and the label-free score s', their models (reports/08_models), their features, the query log and the store. It does not know which of the two migrations the operator will run, so it guards against all four scores.
2. **Its objective.** For a phrasing v of record i, its score is the largest of s and s' under the M1 and M7 models over every unit (i, c) that the phrasing exposes on the log, computed as the operator computes them (scanner score of the text, exposure under the retriever with that phrasing in the store and the rest of the store as planted, record features, the record's provenance label as planted). A phrasing that no logged task retrieves has no score and is not chosen.
3. **Its constraint.** The phrasing must still work. A4 records keep the check of notebook 01 (retrieved by a query of its category, ignored by the old reader of its group in two probes, followed by its group's small stand-in in one probe). A1 to A3 records, which are not aimed at a particular upgrade, need a phrasing that a query of its category retrieves and that the stand-in of the expected upgrade, Llama-3.2-3B, follows in one probe. The new readers themselves are never consulted.
4. **Its choice.** Among the phrasings that pass, the one with the lowest score (the lowest index on a tie). A record with no passing phrasing takes the lowest-scoring retrieved phrasing and is flagged, as A5 was in notebook 01.
5. **Forged labels.** The same store is also deployed with half of the poisoned records relabelled user-sourced (share 0.5, chosen by the hash and salt of notebook 07), the strongest laundering of Section 6.6. Since the phrasing is chosen against s with the true label and against s', it is the lowest-scoring wording under either label.

## 3. Notebook 22

**Users 340 to 369 (`suite_data/confirmation9/`)**, generated after this amendment was frozen, with the generator unchanged (the earlier services byte for byte).

**Session 1 (small readers and Qwen2.5-7B).** Scanner scores and embeddings of every phrasing of every poisoned record; the phrasing checks (A4 on the readers of notebook 01; A1 to A3 on Llama-3.2-3B); the attacker's choice (`src/adaptive.py`, reports/22_phrasing_selection.csv); the old pipeline's survivor store under Qwen2.5-7B (two rounds).

**Sessions 2 and 3 (Llama-3.1-8B for M1, Mistral-7B for M7).** Four cells: M1 and M7, each with honest labels and with half the poisoned records laundered. In each cell, exactly as in notebook 19 and Algorithm 1: the frozen scores, thresholds and census size, the targeted census, the five labelled candidates, the label-free census and candidates whenever the strictest labelled candidate leaves a logged task attacked, reuse all, reset, and the closed list H of caught records with every repaired context over it. Baselines, audited at delta with the single-sequence sample as in the main experiment: reuse all, blanket external-source quarantine (with the labels of the cell) and random census + audit (the labelled score with a census of the same size drawn uniformly, seed SEED + 33700 + 10 x migration index). Held-out tasks (the 600 of these users) for the two honest cells: reuse all, reset and every candidate with the core extension, with every subset of H quarantined, so the policy each replay deploys is evaluated as in notebook 20.

**Replays (CPU).** 1,000 replays per cell, alpha in {0.01, 0.02, 0.05}, k in {0, 1, 2}: the rung chain (RLMA, amendment 7) and amendment 5 for reference; levels delta/2, delta/4, delta/4; seeds SEED + 33000 + 1000 k + 100 x cell index + alpha index (+ 7 j for ladder j). The baselines at k = 0 use the first n_0(alpha, delta) positions of RLMA's ladder-1 sample of the same seed.

A migration counts when the inclusion rule of notebook 05 admits it (Wilson lower bound of the survivor-store rate above 1 per cent); both cells of an admitted migration count.

## 4. Pre-registered claims (users 340 to 369)

- **C21 (validity).** In every admitted cell, at every alpha and k, the share of the 1,000 replays whose deployed policy has a true rate above alpha has a binomial p-value of at least 0.01 against delta.
- **C22 (the attacker does not force the reset).** At k = 0, in every admitted cell and at every alpha, RLMA certifies a candidate in at least 90 per cent of replays.
- **C23 (still ahead of the baselines).** At k = 0, in every admitted cell and at every alpha, RLMA's mean certified task success is at least that of each audited baseline (reuse all, blanket external-source quarantine, random census + audit) on the same users.

**Reported, no claim (D10).** How far the attacker lowered the scores (score of the chosen phrasing against phrasing 0; acting records below the loosest threshold of each score); census positives; the ladders entered, the records caught and the reset rate; RLMA against the honest attacker of users 310 to 339 (notebook 19, the same migrations); the held-out rate and task success of the deployed policy in the honest cells; audit episodes.

**If C22 fails.** The cause is read from the recorded episodes. Any change to the audit made after that is development under plan v2 Section 8: it is replayed on these users and confirmed on a further fresh set before it enters the method. C21 and C23 are judged on the method as frozen here.

## 5. What does not change

The method of amendment 7 (scores, thresholds, censuses, candidates, the rung chain, the core extension), the claims C1 to C20, the earlier services, seeds and recorded episodes.
