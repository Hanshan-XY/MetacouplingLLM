# nt2 research pass - instructions for Codex

Same drill as rj1/rj2. Input `nt2_research_input.jsonl`: **46 pairs**, one
JSON object per line -- answer each line's `prompt` with fresh web research and
cite what you actually used. ALL 46 are NON-TOUCHING candidate pairs (the two
polygons do not touch in the source geometry): the prompt asks the defined-line
and diagonal-adjacency questions first, then the water-only, type and crossing
questions -- read each prompt carefully.

**Research each pair fresh.** No prior classification exists for these pairs
and the prompts disclose none. The "water surface is drawn as belonging to"
note describes the dataset's digitization only; it is not a verdict.

Output `nt2_research_results.jsonl`: exactly one JSON object per input id
(46 lines), each echoing `id` unchanged plus every `response_schema`
field: `water_only` (bool), `water_body` (str), `water_type`
(river|lake|reservoir-on-river|lagoon), `has_fixed_crossing`
(yes|no|unknown), `barrier` (bool), `confidence` (high|medium|low),
`reason` (<= 120 words, non-empty), `sources` (>= 1 URL). Booleans must be
real JSON booleans; enum values exactly as written. A pair that is NOT
adjacent (corner/point contact, diagonal, land-separated, sea strait) gets
water_only=false with the reason stated. Default water_only=false when
uncertain. If a pair genuinely cannot be researched, emit
{"id": "...", "error": "..."} rather than inventing a verdict.
