# nt3 research pass - instructions for Codex

Same drill as nt2. Input `nt3_research_input.jsonl`: **33 pairs**, one JSON
object per line -- answer each line's `prompt` with fresh web research and cite
what you actually used. ALL 33 are NON-TOUCHING candidate pairs nominated by the
corridor census's short-gap presence rule only (gap under 1 km, low share of the
corridor in mapped water). Most are expected to be harbours, sea straits, urban
waterfronts or wadis, which are NOT adjacency across water; a few may be genuine
narrow river borders. The prompt asks what lies in the gap first, then the
defined-line question, then water-only, type and crossing -- read each prompt.

**Research each pair fresh.** No prior classification exists for these pairs and
the prompts disclose none. The "gap surface is drawn as belonging to" note
describes the dataset's digitization only; it is not a verdict.

Output `nt3_research_results.jsonl`: exactly one JSON object per input id
(33 lines), each echoing `id` unchanged plus every `response_schema` field:
`water_only` (bool), `water_body` (str), `water_type`
(river|lake|reservoir-on-river|lagoon), `has_fixed_crossing` (yes|no|unknown),
`barrier` (bool), `confidence` (high|medium|low), `reason` (<= 120 words,
non-empty), `sources` (>= 1 URL). Booleans must be real JSON booleans; enum
values exactly as written. A pair that is NOT adjacent (sea-separated, dry gap,
corner/point contact, third unit between) gets water_only=false with the reason
stated. Default water_only=false when uncertain. If a pair genuinely cannot be
researched, emit {"id": "...", "error": "..."} rather than inventing a verdict.
