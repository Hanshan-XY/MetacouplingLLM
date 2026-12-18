# gs1 research pass - instructions for Codex

Same drill as dc1. Input `gs1_research_input.jsonl`: **19 pairs** (17 domestic,
2 cross-border), one JSON object per line -- answer each line's `prompt` with
fresh web research and cite what you actually used. All are existing edges (the two
polygons touch) nominated by the deterministic screen's creek band: at least half
of the border lies within 500 m of a small watercourse (below 10 m3/s) that no
larger river, lake or named Natural Earth feature explains. Expect most to follow a
brook or wadi for only part of their length, or to run near one; some will be
genuine small-stream borders. Read each prompt: it gives the border length and the
screen shares, then asks the whole-border question, the type and the crossing.

**Research each pair fresh.** No prompt discloses a prior classification - do not
assume one exists.

Output `gs1_research_results.jsonl` in this directory: exactly one JSON object per
input id (19 lines), echoing `id` unchanged plus every `response_schema`
field. Booleans must be real JSON booleans; enum values exactly as written;
`reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false when
uncertain. If a pair genuinely cannot be researched, emit
{"id": "...", "error": "..."} rather than inventing a verdict.
