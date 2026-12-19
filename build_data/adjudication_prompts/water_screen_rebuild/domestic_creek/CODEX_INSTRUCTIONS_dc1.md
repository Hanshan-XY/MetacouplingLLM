# dc1 research pass - instructions for Codex

Same drill as nt2/nt3, in two batches. Inputs `dc1_research_input_b1.jsonl`
(**358 pairs**) and `dc1_research_input_b2.jsonl` (**357 pairs**), one JSON
object per line -- answer each line's `prompt` with fresh web research and cite
what you actually used. ALL 715 are DOMESTIC ADM1 borders (existing edges, the two
polygons touch) nominated by the deterministic screen's creek band: at least
half of the border lies within 500 m of a small watercourse (below 10 m3/s)
that no larger river, lake or named Natural Earth feature explains. Most are
expected to be borders that follow a brook or wadi for only part of their
length, or run near one; some will be genuine small-stream borders. The prompt
gives the border length and the screen shares, then asks the whole-border
question, the type and the crossing -- read each prompt.

**Research each pair fresh.** No prior classification exists for these pairs
and the prompts disclose none. The screen context describes the dataset's
geometry only; it is not a verdict.

Outputs `dc1_research_results_b1.jsonl` and `dc1_research_results_b2.jsonl`:
exactly one JSON object per input id (358 and 357 lines), each echoing `id`
unchanged plus every `response_schema` field: `water_only` (bool), `water_body`
(str), `water_type` (river|lake|reservoir-on-river|lagoon), `has_fixed_crossing`
(yes|no|unknown), `barrier` (bool), `confidence` (high|medium|low), `reason`
(<= 120 words, non-empty), `sources` (>= 1 URL). Booleans must be real JSON
booleans; enum values exactly as written. A border that leaves the watercourse
for a named dry segment (ridge, surveyed line, road, cadastral line) gets
water_only=false with the dry segment named. Default water_only=false when
uncertain. If a pair genuinely cannot be researched, emit
{"id": "...", "error": "..."} rather than inventing a verdict.
