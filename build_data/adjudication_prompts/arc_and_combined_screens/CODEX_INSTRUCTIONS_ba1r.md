# ba1 research pass, second tranche - instructions for Codex

Same drill as `CODEX_INSTRUCTIONS_ba1.md`. Input `ba1r_research_input.jsonl`: **10 pairs** (9 domestic,
1 cross-border), one JSON object per line -- answer each line's `prompt` with fresh web research and cite what you
actually used. All are existing edges of the adjacency database nominated by the deterministic water screens (here the
Natural Earth river screen at one of its wider widths). Read each prompt: it gives the border's geometry and the screen
shares, then asks the whole-border question, the type and the crossing.

**Research each pair fresh.** No prompt discloses a prior classification - do not assume one exists.

Output `ba1r_research_results.jsonl` in this directory: exactly one JSON object per input id (10 lines),
echoing `id` unchanged plus every `response_schema` field. Booleans must be real JSON booleans; enum values
exactly as written; `reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false when
uncertain. If a pair genuinely cannot be researched, emit {"id": "...", "error": "..."} rather than
inventing a verdict.
