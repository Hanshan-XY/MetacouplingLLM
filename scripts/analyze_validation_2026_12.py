# -*- coding: utf-8 -*-
"""Score the December 2026 validation sample (docs/VALIDATION_SAMPLING_PLAN_2026-12.md, section 5).

Reads the key (drawn_ids.json) and the three rated worksheets under
build_data/water_screen_rebuild/validation_2026-12/, checks that every rated
item is the pair the key drew, and reports:
  X+  precision of the crossing flags both passes confirmed (error: rated No)
  X-  missed crossings among the no-crossing flags both passes confirmed (error: rated Yes)
  M   missed water-only borders among the borders no screen nominated (error: rated Yes)
  R   agreement of the second rater with the maintainer's decisions: Cohen's kappa for the
      20 new rows, by group, and pooled with the July study's 30 rows.
Intervals: exact Clopper-Pearson (two-sided 95%; one-sided 95% upper bound when k = 0);
kappa SE = sqrt(po(1-po) / (n(1-pe)^2)), the formula behind the July study's [0.69, 1.00].

Run:  python scripts/analyze_validation_2026_12.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

from scipy.stats import beta

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = Path(__file__).resolve().parent.parent
V = REPO / "build_data" / "water_screen_rebuild" / "validation_2026-12"
FILES = {"X": "worksheet_X_fixed_crossings_reviewed.csv", "M": "worksheet_M_non_nominated_borders_reviewed_EN.csv",
         "R": "worksheet_R_second_rater.csv"}
ANSWER = {"X": "fixed_crossing", "M": "water_only", "R": "answer"}
JULY_IRR = {("Yes", "Yes"): 14, ("Yes", "No"): 1, ("No", "Yes"): 1, ("No", "No"): 14}   # docs/VALIDATION_STUDY.md

key = json.loads((V / "drawn_ids.json").read_text(encoding="utf-8"))["items"]
rated = {}
for s, f in FILES.items():
    for r in csv.DictReader(open(V / f, encoding="utf-8-sig")):
        assert r["pair"] == key[r["item"]]["pair"], (f, r["item"], r["pair"], key[r["item"]]["pair"])
        a = r[ANSWER[s]].strip()
        assert a in ("Yes", "No", "NA"), (f, r["item"], a)
        rated[r["item"]] = {**r, "answer": a}
assert set(rated) == set(key), set(key) ^ set(rated)


def cp(k: int, n: int) -> str:
    if k == 0:
        return f"0% (one-sided 95% upper bound {100 * (1 - 0.05 ** (1 / n)):.1f}%)"
    lo, hi = beta.ppf(0.025, k, n - k + 1), beta.ppf(0.975, k + 1, n - k)
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}%, {100 * hi:.1f}%]"


def group(stratum: str, error_answer: str, label: str, population: int = 0) -> None:
    items = sorted(i for i, x in key.items() if x["stratum"] == stratum)
    na = [i for i in items if rated[i]["answer"] == "NA"]
    n = len(items) - len(na)
    err = [i for i in items if rated[i]["answer"] == error_answer]
    ok = n - len(err)
    print(f"{label}: {len(items)} sampled, {len(na)} NA, {n} rated, {len(err)} errors -> error rate {cp(len(err), n)}"
          + ((f"; precision {100 * ok / n:.1f}% (one-sided 95% lower bound {100 * 0.05 ** (1 / n):.1f}%)" if not err else
              f"; precision {100 * ok / n:.1f}% [{100 * (1 - beta.ppf(0.975, len(err) + 1, n - len(err))):.1f}%, "
              f"{100 * (1 - beta.ppf(0.025, len(err), n - len(err) + 1)):.1f}%]") if stratum == "X+" else "")
          + (f"; at most {(1 - 0.05 ** (1 / n)) * population:.0f} of the {population:,} borders (one-sided 95%)"
             if population and not err else ""))
    for i in err + na:
        r = rated[i]
        print(f"   {i} {r['pair']} {r['name_a']} - {r['name_b']}: rated {r['answer']}"
              + (f" | {r.get('crossing_name') or r.get('water_body') or ''}" if r.get("crossing_name") or r.get("water_body") else "")
              + (f" | notes: {r['notes']}" if r.get("notes") else ""))


def kappa(table: dict) -> tuple[float, float, float, float, int]:
    n = sum(table.values())
    po = (table[("Yes", "Yes")] + table[("No", "No")]) / n
    p1 = (table[("Yes", "Yes")] + table[("Yes", "No")]) / n   # primary (maintainer) Yes
    p2 = (table[("Yes", "Yes")] + table[("No", "Yes")]) / n   # second rater Yes
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    k = (po - pe) / (1 - pe)
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    return k, po, max(-1.0, k - 1.96 * se), min(1.0, k + 1.96 * se), n


def show(label: str, table: dict) -> None:
    k, po, lo, hi, n = kappa(table)
    print(f"{label}: n = {n}, agreement {round(po * n)}/{n} = {100 * po:.1f}%, kappa = {k:.3f} (95% CI {lo:.2f}-{hi:.2f});"
          f" table [maintainer Yes: {table[('Yes', 'Yes')]} agree, {table[('Yes', 'No')]} second No |"
          f" maintainer No: {table[('No', 'Yes')]} second Yes, {table[('No', 'No')]} agree]")


print("== X: fixed-crossing flags closed by both model passes ==")
group("X+", "No", "X+ confirmed crossing")
group("X-", "Yes", "X- confirmed no crossing")
print("\n== M: borders no screen nominated ==")
group("M:non-nominated", "Yes", "M", json.loads((V / "drawn_ids.json").read_text(encoding="utf-8"))["frames"]["M"])

print("\n== R: second rater vs the maintainer's decisions ==")
tables = {g: {(a, b): 0 for a in ("Yes", "No") for b in ("Yes", "No")} for g in ("water", "crossing")}
na = []
for i, x in sorted(key.items()):
    if not x["stratum"].startswith("R-"):
        continue
    m = "Yes" if x["maintainer_decision"] in ("crossing", "water-only") else "No"
    s = rated[i]["answer"]
    g = "crossing" if x["stratum"].startswith("R-X") else "water"
    if s == "NA":
        na.append(i)
        continue
    tables[g][(m, s)] += 1
    if m != s:
        r = rated[i]
        print(f"   disagreement {i} {r['pair']} {r['name_a']} - {r['name_b']} ({x['stratum']}): maintainer "
              f"{x['maintainer_decision']}, second rater {s}" + (f" | {r['crossing_name']}" if r.get("crossing_name") else ""))
print(f"   NA: {na or 'none'}")
both = {c: tables["water"][c] + tables["crossing"][c] for c in tables["water"]}
show("water-border decisions (R-W)", tables["water"])
show("crossing decisions (R-X)", tables["crossing"])
show("all 20 new rows", both)
show("July study's 30 rows", JULY_IRR)
show("pooled 50 rows", {c: both[c] + JULY_IRR[c] for c in both})
