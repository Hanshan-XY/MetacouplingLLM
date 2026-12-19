# gd1 research pass - instructions for Codex

Same drill as the earlier campaigns. Input `gd1_research_input.jsonl`: **44 pairs**, one JSON object per line --
answer each line's `prompt` with fresh web research and cite what you actually used. Two kinds, and each prompt says
which it is -- read it carefully:

- **33 existing edges** of the adjacency database (26 domestic, 7 cross-border; 3 nominated by a lake screen),
  nominated by the deterministic water screens: at least half of the border (40% for lakes) lies within the screen's width
  of a river or lake feature in Natural Earth, HydroRIVERS or HydroLAKES, or in two of those layers together. The prompt
  gives the border's geometry and the screen shares, then asks the whole-border question, the type and the crossing.
- **11 NON-TOUCHING candidate pairs** (9 domestic, 2 cross-border) from the corridor census: the two polygons do
  not touch. The prompt asks the defined-line and diagonal-adjacency questions.

**Research each pair fresh.** No prompt discloses a prior classification - do not assume one exists.

Output `gd1_research_results.jsonl` in this directory: exactly one JSON object per input id (44 lines), echoing
`id` unchanged plus every `response_schema` field. Booleans must be real JSON booleans; enum values exactly as written;
`reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false when uncertain. If a pair genuinely
cannot be researched, emit {"id": "...", "error": "..."} rather than inventing a verdict.
