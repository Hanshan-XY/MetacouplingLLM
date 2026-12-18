# cc1 research pass - instructions for Codex

Same drill as the earlier campaigns. Input `cc1_research_input.jsonl`: **122 pairs** (101 domestic, 21 cross-border),
one JSON object per line -- answer each line's `prompt` with fresh web research and cite what you actually used. All are
candidate pairs from the corridor census that are NOT edges of the adjacency database, and each prompt says which kind it
is -- read it carefully:

- **45 pairs whose polygons meet only at a single point** and do not otherwise touch;
- **77 pairs whose polygons do not touch.**

The prompt gives the geometry and the transects' proximity to mapped water, then asks the defined-line and
diagonal-adjacency questions first, then the water-only, type and crossing questions. A meeting at a point or corner is
not adjacency.

**Research each pair fresh.** No prompt discloses a prior classification - do not assume one exists. Work from the
prompts and the web only: do not open any other file in this folder or the repository.

Output `cc1_research_results.jsonl` in this directory: exactly one JSON object per input id (122 lines), echoing `id`
unchanged plus every `response_schema` field. Booleans must be real JSON booleans; enum values exactly as written;
`reason` <= 120 words, non-empty; `sources` >= 1 URL. A pair that is NOT adjacent (corner/point contact, diagonal,
land-separated, sea strait) gets water_only=false with the reason stated. Default water_only=false when uncertain. If a
pair genuinely cannot be researched, emit {"id": "...", "error": "..."} rather than inventing a verdict.
