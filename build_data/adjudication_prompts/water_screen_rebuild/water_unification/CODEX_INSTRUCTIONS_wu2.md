# wu2 water-border research pass — instructions for Codex

## Task

You are performing the **research pass** (pass 1 of 2) of a two-pass audit of
water-only border classifications in a subnational (ADM1) geographic adjacency
database built from World Bank Official Boundaries. Pass 2 (an independent
adversarial judgment on a different model family) runs elsewhere and will try to
refute your verdicts — so report what the evidence supports, cite it, and mark
uncertainty honestly rather than guessing.

This is a **4-pair** run. These are the last four rows in the database that were
never put through this process; everything else already has been.

## Input

`wu2_research_input.jsonl` — one JSON object per line, **4 pairs**. Each line has:

- `id` — pair identifier, e.g. `"ZWE008<->ZWE011"` (echo it back unchanged)
- `prompt` — the fully rendered research question. **Answer this prompt.** It
  carries the pair identity, arc length, the three questions and the rubric.

**Research each pair fresh.** The prompts do not disclose the current shipped
verdict, water body, type, or crossing flag. Do not assume any prior
classification.

## Three of the four are unusual — read this

In `KHM000<->KHM004`, `KHM000<->KHM006` and `ZWE008<->ZWE011`, **one unit is the
lake itself**: the water surface is administered as its own ADM1 unit, unnamed in
the source data. The prompt tells you which unit and what it is (Tonle Sap;
Lake Kariba), because otherwise the question is unanswerable.

**Do not reason "one unit is a lake, therefore the border is water."** That
inference is exactly what this pass exists to test, not to repeat. The prior
record asserted the border is "shoreline by construction" — which was never
actually checked. Your job is to check it. Two things decide these three:

1. **Does the shared boundary follow the waterline for essentially its whole
   length?** Or does part of it run over dry land — a floodplain, a reclaimed or
   seasonally exposed margin, an island, or a straight surveyed segment cutting
   across a bay? These are long arcs (73 km, 97 km, 418 km), so a non-water
   stretch is entirely possible.
   - For **Tonle Sap** specifically: the lake's area swings enormously between
     dry and wet season. State whether the mapped unit boundary follows the
     wet-season or dry-season shoreline, and whether that changes your answer.
2. **Is there any fixed crossing** — bridge, causeway, or **dam-top road** — with
   one end in the land province and the other inside the water-surface unit?
   - For **Kariba**: the dam wall carries a road. Determine which administrative
     units its two ends actually fall in. Do not assume.

The fourth pair, `ITA005<->ITA020`, is an ordinary province-to-province river
border and needs none of the above.

## What each verdict must decide

1. `water_only` — does essentially the ENTIRE shared border follow water? More
   than ~20% dry land / watershed ridge / surveyed line ⇒ `false`. The **number**
   of water bodies is irrelevant; only the absence of non-water matters.
2. `water_type` — one of `river` | `lake` | `reservoir-on-river` | `lagoon`.
   Use **`reservoir-on-river`** when the body is an impoundment of a river (a dam
   reservoir): the border legally follows the river and the reservoir is its
   flooded channel. Lake Kariba is a live case for this distinction — decide it
   on the evidence.
3. `has_fixed_crossing` — `yes` | `no` | `unknown`. A road/rail bridge, causeway,
   **dam-top road**, or tunnel lying in BOTH units.
4. `barrier` — for the **river** pair only: is the water a genuine movement
   barrier (unfordable perennial river)? For the three lake-class pairs set
   `barrier: true` (vacuous for a real lake) and put the movement question in
   `has_fixed_crossing`.
5. Name the water body, assess confidence, and give a concise reason **citing the
   sources you actually used**.

## Web research is REQUIRED

Every pair must be researched against live web sources. Prefer official /
authoritative geography: boundary treaties, national mapping agencies, UN/OCHA
maps, provincial gazetteers, established encyclopedic sources. An OSM-only
absence proves nothing — OSM and the World Bank polygons are independently
digitized datasets.

**Validator gates for this run (N=4, so they differ from the large batches):**

- **All 4 records must cite at least one external source.** With only four pairs
  there is no room for an uncited verdict.
- The usual 25%-template-prefix gate is **waived**, because
  `KHM000<->KHM004` and `KHM000<->KHM006` are genuinely near-identical questions
  (same lake, neighbouring provinces) and similar reasoning is legitimate there.
  In exchange: **those two records must each state a province-specific finding** —
  what you found for *that* province's stretch of shoreline. Two identical
  reasons that say nothing province-specific will be rejected.

## Output

Write `wu2_research_results.jsonl` in this directory — one JSON object per line,
one per input `id`:

```json
{"id": "ZWE008<->ZWE011",
 "water_only": true,
 "water_type": "lake",
 "water_body": "Lake Kariba",
 "has_fixed_crossing": "no",
 "barrier": true,
 "confidence": "medium",
 "reason": "concise justification citing the sources actually used",
 "sources": ["https://...", "https://..."]}
```

Rules: echo `id` unchanged; `water_only` and `barrier` must be real JSON booleans
(not strings); `water_type` and `has_fixed_crossing` must use the exact enum
values above; `confidence` is `low` | `medium` | `high`; `reason` must be
non-empty. If you genuinely cannot research a pair, emit the record with
`{"error": "..."}` rather than inventing a verdict.
