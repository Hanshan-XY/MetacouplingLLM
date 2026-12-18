# ba1 research pass - instructions for Codex

Same drill as the earlier campaigns. Input `ba1_research_input.jsonl`: **63 pairs** (56 domestic,
7 cross-border; 7 nominated by a lake screen), one JSON object per line -- answer each line's `prompt`
with fresh web research and cite what you actually used. All are existing edges of the adjacency database
nominated by the deterministic water screens: at least half of the border (40% for lakes) lies within the
screen's width of a river or lake feature in Natural Earth, HydroRIVERS or HydroLAKES, or in two of those
layers together. Read each prompt: it gives the border's geometry and the screen shares, then asks the
whole-border question, the type and the crossing.

**Research each pair fresh.** No prompt discloses a prior classification - do not assume one exists.

Output `ba1_research_results.jsonl` in this directory: exactly one JSON object per input id (63 lines),
echoing `id` unchanged plus every `response_schema` field. Booleans must be real JSON booleans; enum values
exactly as written; `reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false when
uncertain. If a pair genuinely cannot be researched, emit {"id": "...", "error": "..."} rather than
inventing a verdict.
