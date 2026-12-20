# Validation study — December 2026 (results)

Plan: `docs/VALIDATION_SAMPLING_PLAN_2026-12.md`, written before the draw.
Sampler: `scripts/draw_validation_sample_2026_12.py` (seed 20261219; it
reproduces the drawn sample byte for byte from the frames, and the key records
the SHA-256 of the plan and of the sampler). Scoring:
`scripts/analyze_validation_2026_12.py`. Worksheets, key and scored output:
`build_data/water_screen_rebuild/validation_2026-12/` (local audit archive;
this file is the citable record). Rated on 2026-12-20: X and M by the
maintainer, R by the second rater, each blind to the database's answer.

The scorer reproduces the July study's agreement figure from its published
2×2 table (κ = 0.867, 95% CI 0.69–1.00) before scoring the new rows.

## Frames

| group | frame | size (pool drawn from) | sampled |
|---|---|---|---|
| X+ | fixed-crossing flags closed by a clean two-model confirmation, flag = crossing | 216 (216) | 25 |
| X− | the same, flag = no crossing | 185 (170) | 25 |
| M | shipped edges no screen nominated | 5,135 (5,123) | 50 |
| R-W+ | maintainer acceptances (tier-A water-only rows) | 561 (512) | 5 |
| R-W− | rejected nominations closed with the maintainer (674 listed, 289 ruled) | 963 (927) | 5 |
| R-X+ / R-X− | maintainer crossing decisions, crossing / no crossing | 172 / 251 (172 / 247) | 5 / 5 |

The pools leave out pairs with a World Bank placeholder unit and, for R-W, the
July study's 180 rows; R-X also left out the July rows and the X sample at the
draw. Counts are those of the database when the sample was drawn.

## Results

| group | rated | NA | errors | estimate | 95% interval¹ |
|---|---|---|---|---|---|
| **X+** — confirmed crossings | 25 | 0 | 0 | precision **100%** | ≥ 88.7% (one-sided) |
| **X−** — confirmed no crossing | 25 | 0 | 1 | missed-crossing rate **4.0%** | [0.1%, 20.4%] |
| **M** — borders no screen nominated | 49 | 1 | 0 | missed water-only borders **0%** | ≤ 5.9% (one-sided), at most 304 of the 5,123 borders |

¹ Exact Clopper–Pearson; with no error, the one-sided 95% bound.

**Agreement on the maintainer's decisions** (second rater against the
maintainer's decision as it stood when the sample was drawn):

| rows | agreement | Cohen's κ | 95% CI |
|---|---|---|---|
| water-border decisions (R-W) | 9/10 | 0.800 | 0.43–1.00 |
| crossing decisions (R-X) | 10/10 | 1.000 | — |
| all 20 new rows | 19/20 (95.0%) | 0.900 | 0.71–1.00 |
| with the July study's 30 rows | 47/50 (94.0%) | 0.880 | 0.75–1.00 |

κ's standard error is √(p₀(1 − p₀) / (n(1 − pₑ)²)), as in the July study; the
crossing group's perfect agreement has no meaningful interval. Pooled 2×2
table (maintainer × second rater): Yes/Yes 23, Yes/No 2, No/Yes 1, No/No 24.

## Errors, disagreements and NAs, with the rulings they led to

All three were researched (sources in the rulings) and ruled by the
maintainer on 2026-12-20; the estimates above are computed on the ratings as
made, before the corrections.

1. **X31 — COG003↔COG009 (Cuvette–Plateaux, Alima River): a missed
   crossing.** The RN2 road bridge over the Alima at Oyo (OpenStreetMap way
   79513670; ends about −1.16268, 15.96732 in Cuvette and −1.16192, 15.96580 in
   Plateaux) links the two departments: Congo's Loi n° 13-2017 bounds Oyo's
   commune by the Alima on its south-west side, and the agriculture ministry's
   2011 department monographs put the Cuvette–Plateaux line on the Alima. The
   flag had been closed as no crossing because the bridge lies 1,121 m from the
   World Bank line, which runs a median 534 m (up to 1.8 km) off the Alima near
   Oyo, so the location test failed. **Ruling:** fixed crossing, the location
   test overridden for this pair. Congo's 2024 reform moved the west bank into
   the new Nkéni-Alima department; the database keeps the World Bank release's
   twelve departments.
2. **R19 — MYS003↔THA032 (Kelantan–Narathiwat, Golok River): the one
   disagreement.** The maintainer had accepted the border as water-only in July
   2026 (before the materiality standard of 2026-09-01); the second rater
   answered No. The 1909 Anglo-Siamese boundary protocol and the US State
   Department's International Boundary Study 57 put the boundary on the Golok
   only from the sea to its source at Bukit Jeli, and on a watershed west of
   it; the World Bank line's western 25 km lie 0.5–2 km from any stream.
   **Ruling:** not water-only; the pair is an ordinary land edge. The agreement
   figures keep the decision as drawn.
3. **M39 — JPN007↔JPN016 (Hiroshima–Kagawa): NA.** The two prefectures meet
   only across the sea: Kagawa's World Bank polygon covers part of the Seto
   Inland Sea (3,893 km² against 1,877 km² of land). **Ruling:** not adjacent;
   the contact is denylisted (`docs/FUTURE_EDGE_AUDITS.md` #21, with the other
   sea contacts a scoping screen found, recorded but not ruled).

Count effects: ADM1 edges 8,462 → 8,461 (default lookups 8,446 → 8,445);
water-only pairs 824 → 823, 388 with a fixed crossing (unchanged) and 435
without; moderate (8,026; 8,010 by default) and stringent (7,638; 7,622 by
default) unchanged, the changes cancelling; ADM0 unchanged.
