"""Runs every manuscript script in order (CPU only; reads the committed reports, writes paper/numbers and paper/figures).
From the repository root: python paper/scripts/run_all.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["02_episode_numbers.py", "03_paper_numbers.py", "04_paper_numbers_08.py", "05_paper_numbers_10.py", "06_paper_numbers_15.py",
         "07_wake_rates.py", "08_utility_spread.py", "09_checker_agreement.py", "10_repair_isolation.py", "12_paper_numbers_17_18.py", "13_paper_numbers_19.py", "14_paper_numbers_20.py",
         "15_paper_numbers_22.py", "16_paper_numbers_23.py", "17_paper_numbers_24.py", "18_ladder_sweep.py", "11_figures.py"]   # the figures read the numbers files, so they come last
for step in STEPS:
    print(f"\n===== {step}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / step)], cwd=str(HERE.parents[1]))
    if r.returncode != 0:
        raise SystemExit(f"{step} failed with exit code {r.returncode}")
print("\nall manuscript numbers and figures written")
