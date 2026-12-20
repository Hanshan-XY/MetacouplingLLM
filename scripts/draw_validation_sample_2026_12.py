# -*- coding: utf-8 -*-
"""Draw the December 2026 validation sample (docs/VALIDATION_SAMPLING_PLAN_2026-12.md).

Deterministic for fixed inputs: seed 20261219, every frame sorted by pair id
before drawing. Each frame is counted on the current data and checked against
the documented count before anything is drawn.

Inputs: the shipped data (src/metacouplingllm/data/) and the untracked
campaign records under build_data/water_screen_rebuild/ (the final screen
record mr1_screens.csv, the jr1 rejection audit and the jr1 tranche-2 and ua1
rulings, the July study's drawn ids). Outputs (untracked, for the raters):
three worksheets and the key drawn_ids.json under
build_data/water_screen_rebuild/validation_2026-12/.

Run:  python scripts/draw_validation_sample_2026_12.py
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import random
import runpy
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "src" / "metacouplingllm" / "data"
W5 = REPO / "build_data" / "water_screen_rebuild"
OUT = W5 / "validation_2026-12"
PLAN = REPO / "docs" / "VALIDATION_SAMPLING_PLAN_2026-12.md"
SEED = 20261219
PLACEHOLDER_NAMES = {"Name Unknown", "Under National Administration", "Area under National Administration"}


def pid(a: str, b: str) -> str:
    return "<->".join(sorted((a.strip(), b.strip())))


def rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# ---------------- units and exclusions -------------------------------------------
edges = rows(DATA / "pericoupled_adm1_edge_list.csv")
unit = {}
for r in edges:
    unit[r["ADM1_code_A"]] = (r["ADM1_name_A"], r["ISO_A3_A"])
    unit[r["ADM1_code_B"]] = (r["ADM1_name_B"], r["ISO_A3_B"])
edge_ids = {pid(r["ADM1_code_A"], r["ADM1_code_B"]) for r in edges}
edge_km = {pid(r["ADM1_code_A"], r["ADM1_code_B"]): r["border_length_km"] for r in edges}
placeholder = {c for c, (n, _) in unit.items() if n in PLACEHOLDER_NAMES}


def named(p: str) -> bool:
    return not any(c in placeholder for c in p.split("<->"))


july = json.loads((W5 / "validation" / "drawn_ids.json").read_text(encoding="utf-8"))
july_ids = {pid(*p.split("<->")) for p in july["P"] + july["N"]}
assert len(july_ids) == 180, len(july_ids)

# ---------------- frame X: the 824 water-only rows, flag x route -----------------
water = rows(DATA / "water_classification_pairs.csv")
assert len(water) == 824
W = {}
for r in water:
    p = pid(r["code_a"], r["code_b"])
    route = "auto" if "clean two-model confirmation" in r["source"] else "maintainer"
    W[p] = {"pair": p, "flag": r["has_bridge"] == "True", "route": route, "tier": r["verification_tier"],
            "water_type": r["water_type"], "water_body": r["water_body"], "border_km": r["border_km"]}
routes = Counter(x["route"] for x in W.values())
assert routes == {"auto": 401, "maintainer": 423}, routes
assert Counter(x["flag"] for x in W.values()) == {True: 388, False: 436}
X_frame = {k: sorted((p for p, x in W.items() if (x["flag"], x["route"]) == k and named(p)))
           for k in [(True, "auto"), (False, "auto"), (True, "maintainer"), (False, "maintainer")]}
X_total = Counter((x["flag"], x["route"]) for x in W.values())

# ---------------- frame M: borders no screen nominated ---------------------------
screens = rows(W5 / "rule_rejections" / "mr1_screens.csv")
false_contacts = rows(W5 / "false_contacts" / "false_contacts_screens.csv")
screened = {pid(*r["pair"].split("<->")): r for r in screens}
for r in false_contacts:
    screened.setdefault(pid(*r["pair"].split("<->")), r)
nominated = {p for p, r in screened.items() if r["nominated_by"].strip()}
assert (len(screened), len(nominated)) == (8426, 3291), (len(screened), len(nominated))
non_nominated = set(screened) - nominated
assert len(non_nominated) == 5135 and non_nominated <= edge_ids and not non_nominated & set(W)
M_frame = sorted(p for p in non_nominated if named(p))

# ---------------- frame R: maintainer decisions ----------------------------------
RW_plus = sorted(p for p, x in W.items() if x["tier"] == "A" and named(p) and p not in july_ids)
assert sum(x["tier"] == "A" for x in W.values()) == 561

with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):   # its report; it writes files only as __main__
    A = runpy.run_path(str(W5 / "july_rejections" / "audit_all_rejections_jr1.py"))
rej, cls = A["rej"], A["cls"]
t2 = {A["kp"](x["pair"]): x for x in json.loads((W5 / "july_rejections" / "jr1_t2_rulings.json")
                                                  .read_text(encoding="utf-8"))["rulings"]}
ua1 = json.loads((W5 / "uniform_acceptance" / "ua1_rulings.json").read_text(encoding="utf-8"))
ua1_not = {A["kp"](x["pair"]) for x in ua1["rows"] if x["ruling"] == "not water-only"}
assert len(ua1_not) == 41 and ua1_not <= set(rej)
final = {}
for k in rej:
    if k in ua1_not:
        final[k] = "ruled"
    elif cls[k] in ("OPEN", "on a page"):
        final[k] = "ruled" if t2[k]["bucket"] in "AB" else "listed"
    else:
        final[k] = cls[k]
closure = Counter(final.values())
assert len(rej) == 2827 and closure == {"clean": 1864, "listed": 674, "ruled": 289}, closure
RW_minus = sorted(p for p in (pid(*sorted(k)) for k, v in final.items() if v in ("listed", "ruled"))
                  if named(p) and p not in july_ids)
rej_closure = {pid(*sorted(k)): v for k, v in final.items()}

# ---------------- draws ----------------------------------------------------------
rng = random.Random(SEED)


def draw(pool: list[str], n: int) -> list[str]:
    pool = sorted(pool)
    assert len(pool) >= n
    return rng.sample(pool, n)


X_sample = {k: draw(X_frame[k], 25) for k in [(True, "auto"), (False, "auto")]}   # X+ then X-
M_sample = draw(M_frame, 50)
taken = july_ids | {p for v in X_sample.values() for p in v}
R_sample = {
    "R-W+": draw([p for p in RW_plus if p not in taken], 5),
    "R-W-": draw([p for p in RW_minus if p not in taken], 5),
    "R-X+": draw([p for p in X_frame[(True, "maintainer")] if p not in taken], 5),
    "R-X-": draw([p for p in X_frame[(False, "maintainer")] if p not in taken], 5),
}

# ---------------- worksheets and key ---------------------------------------------
OUT.mkdir(exist_ok=True)


def names(p: str) -> dict:
    a, b = p.split("<->")
    return {"pair": p, "name_a": unit[a][0], "iso_a": unit[a][1], "name_b": unit[b][0], "iso_b": unit[b][1],
            "border_km": edge_km[p]}


def write(fname: str, cols: list[str], items: list[dict]) -> None:
    with open(OUT / fname, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for x in items:
            w.writerow({c: x.get(c, "") for c in cols})
    print(f"wrote {fname}: {len(items)} rows")


key = {"seed": SEED, "plan_sha256": hashlib.sha256(PLAN.read_bytes()).hexdigest(),
       "sampler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       "frames": {"X+": {"flags": X_total[(True, "auto")], "named": len(X_frame[(True, "auto")])},
                  "X-": {"flags": X_total[(False, "auto")], "named": len(X_frame[(False, "auto")])},
                  "R-X+": len(X_frame[(True, "maintainer")]), "R-X-": len(X_frame[(False, "maintainer")]),
                  "M": len(M_frame), "R-W+": len(RW_plus), "R-W-": len(RW_minus),
                  "excluded placeholder pairs": {"M": 5135 - len(M_frame)}},
       "items": {}}

x_items = [(k, p) for k, v in X_sample.items() for p in v]
rng.shuffle(x_items)
rows_x = []
for i, (k, p) in enumerate(x_items, 1):
    item = f"X{i:02d}"
    rows_x.append({"item": item, **names(p), "water_type": W[p]["water_type"], "water_body": W[p]["water_body"]})
    key["items"][item] = {"pair": p, "stratum": "X+" if k[0] else "X-",
                          "database": "crossing" if k[0] else "no crossing"}
write("worksheet_X_fixed_crossings.csv",
      ["item", "pair", "name_a", "iso_a", "name_b", "iso_b", "water_type", "water_body", "border_km",
       "fixed_crossing", "crossing_name", "crossing_lat", "crossing_lon", "notes"], rows_x)

m_items = list(M_sample)
rng.shuffle(m_items)
rows_m = []
for i, p in enumerate(m_items, 1):
    item = f"M{i:02d}"
    rows_m.append({"item": item, **names(p)})
    key["items"][item] = {"pair": p, "stratum": "M:non-nominated", "database": "not water-only"}
write("worksheet_M_non_nominated_borders.csv",
      ["item", "pair", "name_a", "iso_a", "name_b", "iso_b", "border_km", "water_only", "water_body", "notes"],
      rows_m)

r_items = [(g, p) for g, v in R_sample.items() for p in v]
rng.shuffle(r_items)
rows_r = []
for i, (g, p) in enumerate(r_items, 1):
    item = f"R{i:02d}"
    crossing = g.startswith("R-X")
    rows_r.append({"item": item, "question": "fixed crossing" if crossing else "water-only border", **names(p),
                   "water_body": W[p]["water_body"] if crossing else ""})
    decision = ({"R-X+": "crossing", "R-X-": "no crossing", "R-W+": "water-only"}.get(g)
                or f"not water-only ({rej_closure[p]})")
    key["items"][item] = {"pair": p, "stratum": g, "maintainer_decision": decision}
write("worksheet_R_second_rater.csv",
      ["item", "question", "pair", "name_a", "iso_a", "name_b", "iso_b", "border_km", "water_body", "answer",
       "crossing_name", "notes"], rows_r)

with open(OUT / "drawn_ids.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(key, fh, indent=1, ensure_ascii=False)

print("frames:", json.dumps(key["frames"], ensure_ascii=False))
print(f"X {len(x_items)} | M {len(m_items)} | R {len(r_items)} | plan sha256 {key['plan_sha256'][:12]}")
