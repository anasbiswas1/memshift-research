# Manuscript numbers and figures

Every number and figure in the manuscript is produced from the committed reports by the scripts in `paper/scripts`.
Nothing here runs a model: the scripts read `reports/` and `suite_data/` and write JSON files to `paper/numbers` and
600 dpi PNG files to `paper/figures`. Notebook 16 wrote these scripts and ran them (CPU only).

Run everything from the repository root:

    python paper/scripts/run_all.py

| Script | Reads | Writes | Used for |
|---|---|---|---|
| `02_episode_numbers.py` (with `episode_index.py`) | `reports/01_records`, notebook 05 to 07 reports | `episode_numbers.json` | attack families left by the scanner threshold (Figure 7, Section 6.5), cross-category hits (Section 6.1), Mistral-7B on the development store (Table 1), the mechanism example (Figure 2) |
| `03_paper_numbers.py` | notebook 01 to 07 reports | `paper_numbers.json` | testbed, Table 1, Table 2, Figure 3, users 130 to 159 (Table 10), budgets |
| `04_paper_numbers_08.py` | notebook 08 reports | `paper_numbers_08.json` | users 160 to 189: M2 main cell, laundering (Table 6, Figure 9), Table 9 |
| `05_paper_numbers_10.py` | notebook 09 and 10 reports | `paper_numbers_10.json` | users 190 to 219: Tables 3 to 5, Figures 4 to 6 and 10, transferred scores, core extension |
| `06_paper_numbers_15.py` | notebook 11 to 15 reports | `paper_numbers_15.json` | pass rule and joint certificate (Sections 6.4 and 6.10), repair chain (Tables 7 and 9, Figures 8 and 9) |
| `07_wake_rates.py` | `01_flip_summary_main.csv`, `07_flips_dev.csv` | `g1_a123.json` | share of inert A1 to A3 units that wake (Table 2, Section 6.1) |
| `08_utility_spread.py` | notebook 08 and 10 per-task outcomes | `utility_spread.json` | spread of the certified utility over the replays (Table 3 note) |
| `09_checker_agreement.py` | `reports/01_records` | `paper_numbers_checker.json` | the deployable checker against the exact one (Section 7.3) |
| `10_repair_isolation.py` | notebook 14 and 15 per-task outcomes | `paper_numbers_ablation.json` | what the repair adds (Table 8, Section 6.6) |
| `11_figures.py` | the JSON files above | `paper/figures/fig1_*.png` to `fig11_*.png` | the eleven figures, named as in the paper |
| `12_paper_numbers_17_18.py` | notebook 17 and 18 reports | `paper_numbers_17_18.json` | replay and remove against RLMA with the break-even log size, the category-wise audit (amendment 6) |
| `13_paper_numbers_19.py` | notebook 19 reports | `paper_numbers_19.json` | the rung chain (amendment 7): development replay and confirmation on users 310 to 339, claims C19 and C20 |
| `14_paper_numbers_20.py` | notebook 20 reports, notebook 17 comparison | `paper_numbers_20.json` | the rung chain as RLMA's audit on the main users: held-out rate, audit tokens, the category-wise certificate, replay and remove recomputed (amendment 8) |
| `15_paper_numbers_22.py` | notebook 22 reports, notebook 19 replay | `paper_numbers_22.json` | the score-aware attacker on users 340 to 369: its phrasings, RLMA against the baselines with honest and laundered labels, the claims C21 to C23 (amendment 9) |
| `16_paper_numbers_23.py` | notebook 23 reports | `paper_numbers_23.json` | a change of retrieval depth from 5 to 10 with the reader unchanged (M8): the survivor store at both depths, RLMA against the baselines, the claims C24 to C26 (amendment 10) |
| `17_paper_numbers_24.py` | notebook 24 reports | `paper_numbers_24.json` | the audit with up to ten ladders against the score-aware attacker on users 370 to 399, with three ladders for comparison, and the development replays of users 340 to 369 and of M8, the claims C27 to C29 (amendment 11) |
| `18_ladder_sweep.py` | notebook 22 and 24 per-task outcomes | `paper_numbers_ladders.json` | the audit with three to ten ladders against the score-aware attacker and the attacker's scores (Figure 11); reproduces the committed rows with three and ten ladders |

The replays in `08_utility_spread.py` and `10_repair_isolation.py` use the committed audit seeds and must reproduce the
committed `utility_mean` of the notebooks to the last digit; both scripts stop with an error if they do not.
