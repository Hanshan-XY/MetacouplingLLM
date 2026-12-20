# Sampling plan — second validation of the adjacency database (December 2026)

**Status: written before the draw.** The sampler
(`scripts/draw_validation_sample_2026_12.py`) records the SHA-256 of this file
and of itself in the drawn-id key, and is deterministic (fixed seed, frames
sorted by pair id), so the sample is reproducible from this plan and the
frames below. It extends the preregistered July study
(`docs/VALIDATION_SAMPLING_PLAN.md`, results in `docs/VALIDATION_STUDY.md`).
It follows the July design: the maintainer reviews samples of predefined
groups that no human decided, and a second rater checks the maintainer's own
decisions. (A first draft of this plan, written the same day, also sampled the
maintainer's crossing decisions for the maintainer to re-rate; its sample was
discarded before any row was rated.)

## 1. Objective

Three estimates on the shipped ADM1 adjacency database:

1. **Accuracy of the fixed-crossing flags closed without the maintainer,**
   in both directions: how often a flag that both model passes confirmed as a
   crossing is wrong (the pair is wrongly kept under `moderate`), and how often
   a flag they confirmed as no crossing misses one (the pair is wrongly
   dropped).
2. **Missed water-only borders** among the borders that no screen nominated,
   which no earlier check covered.
3. **Inter-rater agreement on maintainer decisions:** 20 new double-rated
   rows, so that agreement rests on 50 rows (the July study's 30 plus these
   20) and covers the maintainer's own decisions, which the July rows did not.

## 2. Populations and strata

Every frame excludes pairs with a World Bank placeholder unit (units named
"Name Unknown", "Under National Administration" or "Area under National
Administration"; the July study drew such pairs and rated them NA). The
estimates therefore apply to pairs of named units only. The sampler counts
each frame on the current data and stops if a documented count differs.

- **X — fixed-crossing flags closed without the maintainer.** Of the 824
  water-only pairs, 401 have a flag closed by a clean high-confidence
  confirmation by both model passes (read from each row's `source`); the
  maintainer decided the other 423 (270 confirmations checked, 90 map rulings,
  63 flags set in campaign `jr1`), which R-X samples. Two groups by the shipped
  flag (`has_bridge`): **X+**, confirmed with a crossing, and **X−**,
  confirmed without one. **n = 25 from each.**
- **M — borders no screen nominated (5,135 edges).** The rows of the final
  screen record (`build_data/water_screen_rebuild/rule_rejections/mr1_screens.csv`)
  whose `nominated_by` is empty; every one is a shipped edge and none is
  water-only. **Simple random sample, n = 50.**
- **R — maintainer decisions for the second rater (n = 20),** disjoint from
  the July study's 180 rows:
  - **R-W+**, 5 of the tier-A water-only rows (561; every tier-A row carries a
    maintainer ruling);
  - **R-W−**, 5 of the 963 rejected nominations closed with the maintainer
    (674 listed for the maintainer and not overridden, 289 ruled), derived
    from the rejection audit of campaign `jr1` and the rulings of `jr1`
    tranche 2 and `ua1`;
  - **R-X+** and **R-X−**, 5 maintainer-route crossing decisions with a
    crossing and 5 without.

## 3. Randomization

One generator, Python `random.Random(20261219)`, used in a fixed order: X+,
X−, M, R-W+, R-W−, R-X+, R-X−, then the row order of each
worksheet. Each frame is sorted by pair id before drawing. Worksheets show
neither the stratum nor the database's answer and list rows in random order;
the key (`drawn_ids.json`) holds both and stays with the analyst until rating
is finished.

## 4. Rating protocol

Raters work from authoritative maps, in the frame of the pinned World Bank
release (2026-05-14), as in July. Answers are **Yes**, **No** or **NA**
(cannot determine; excluded from denominators and itemized).

- **Fixed crossing (X, and R-X rows):** does at least one fixed crossing link
  the two units? A fixed crossing is a structurally complete road or railway
  bridge, causeway, dam-top road or tunnel, open to traffic, with its ends in
  the two units. Ferries, fords, footbridges and crossings under construction
  do not count. Record the crossing's name and coordinates for a Yes.
- **Water-only border (M, and R-W rows):** does the shared border follow
  water along its whole length? A dry part that is digitization noise does not
  matter; a named surveyed line, a ridge or watershed stretch, or an overland
  connector makes the answer No, whatever its share of the border (the
  maintainer's materiality standard of 2026-09-01). Record the water body for
  a Yes.

X and M are rated by the primary rater (the maintainer), blind to the flag. R
is rated by the second rater, blind to the maintainer's decisions.

## 5. Analysis (prespecified)

- **X:** an error is an X+ row rated No (false keep) or an X− row rated Yes
  (a missed crossing, so a false drop). Per group, k/n with an exact 95%
  Clopper–Pearson interval: precision among X+ (1 − the false-keep rate) and
  the false-omission rate among X−.
- **M:** an error is a row rated Yes (a missed water-only border). k/n with an
  exact interval; with no error, the one-sided 95% upper bound (5.8% at
  n = 50), also stated as a number of borders out of 5,135.
- **R:** Cohen's κ with a 95% interval for the 20 new rows, for the
  water-border and crossing groups (10 each; their intervals will be wide and
  are reported as such), and pooled with the July study's 30 rows.
- No pass/fail gate. Every confirmed error is corrected through the
  reviewed-manifest path and listed in the results record.

## 6. Scope

The estimates cover the database's shipped classification of named units. M
measures misses among the borders the screens left out; it is not a recall
estimate against an unknown true set of water borders outside the edge list.
