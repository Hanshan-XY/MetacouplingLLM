# rj1 rejection-unification research pass - instructions for Codex

## Task

You are performing the **research pass** (pass 1 of 2) of a two-pass audit of
candidate water-only borders in a subnational (ADM1) geographic adjacency
database built from World Bank Official Boundaries. Pass 2 (an independent
adversarial judgment on a different model family) runs elsewhere and will try to
refute your verdicts - so report what the evidence supports, cite it, and mark
uncertainty honestly rather than guessing.

## Input

`rj1_research_input.jsonl` - one JSON object per line, **48 pairs**. Each line
has:

- `id` - pair identifier, e.g. `"BLR002<->UKR002"` (echo it back unchanged)
- `prompt` - the fully rendered research question for this pair. **Answer this
  prompt.** It contains the pair identity, geometric/screen context, the three
  questions and the rubric. The other fields are the same data in structured
  form for convenience.

**Research each pair fresh.** The prompts deliberately do NOT disclose any
prior classification - do not assume one exists. 4 of the 48 are
lake-class nominations and 44 are river-class; the prompt tells you which
and includes the matching rubric.

## Output

`rj1_research_results.jsonl` - one JSON object per line, one line per input
pair, in any order but **exactly one line per id**. Each object: the `id`
echoed unchanged plus every field of `response_schema`:

```json
{"id": "...", "water_only": false, "water_body": "...",
  "water_type": "river", "has_fixed_crossing": "no", "barrier": true,
  "confidence": "high", "reason": "<=120 words", "sources": ["..."]}
```

Rules: `sources` >= 1 URL per pair; `reason` <= 120 words; default
water_only=false when uncertain and say so.
