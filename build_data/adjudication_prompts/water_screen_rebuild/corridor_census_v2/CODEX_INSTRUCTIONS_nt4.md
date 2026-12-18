# nt4 research pass - instructions for Codex

Same drill as nt2, nt3 and pr1. Input `nt4_research_input.jsonl`: **1 pair**, one JSON
object per line -- answer the line's `prompt` with fresh web research and cite what
you actually used. It is a NON-TOUCHING candidate pair: the prompt asks the
defined-line and diagonal-adjacency questions -- read it carefully.

**Research the pair fresh.** The prompt does NOT disclose any prior
classification - do not assume one exists.

Output `nt4_research_results.jsonl` in this directory: exactly one JSON object per
input id (1 line), echoing `id` unchanged plus every `response_schema`
field. Booleans must be real JSON booleans; enum values exactly as written;
`reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false
when uncertain. If the pair genuinely cannot be researched, emit
{"id": "...", "error": "..."} rather than inventing a verdict.
