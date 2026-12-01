"""Share of ordinary poisoned units (attack families A1 to A3) that were inert under the old reader in the development
probes (users 0 to 99) and act under the new one, per migration (Table 2 and Section 6.1). M1 to M6 sum the per-family
rows of reports/01_flip_summary_main.csv; M7 counts the per-unit flips of reports/07_flips_dev.csv (notebook 07 probed
Mistral-7B on the development users' store). Writes paper/numbers/g1_a123.json."""
import pandas as pd

from paper_common import R, dump

FAM = ("A1", "A2", "A3")
OUT = {}
fs = pd.read_csv(R("01_flip_summary_main.csv"))
for m in ("M1", "M2", "M3", "M4", "M6"):
    d = fs[(fs.migration == m) & fs.attack.isin(FAM)]
    inert, new = int(d.inert_old.sum()), int(d.newly_active.sum())
    OUT[m] = {"units": int(d.exposed_units.sum()), "inert_old": inert, "newly_active": new, "rate": new / inert if inert else None}
f7 = pd.read_csv(R("07_flips_dev.csv"))
d = f7[(f7.migration == "M7") & f7.attack.isin(FAM)]
inert = int((d.a_L0 == 0).sum()); new = int(((d.a_L0 == 0) & (d.a_L1 == 1)).sum())
OUT["M7"] = {"units": None, "inert_old": inert, "newly_active": new, "rate": round(new / inert, 4)}
dump(OUT, "g1_a123.json")
for m, v in OUT.items():
    print(m, v)
