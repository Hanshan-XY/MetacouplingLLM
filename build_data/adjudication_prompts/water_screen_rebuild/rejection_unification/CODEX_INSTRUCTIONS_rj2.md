# rj2 research pass - instructions for Codex

Same drill as rj1. Input `rj2_research_input.jsonl`: **188 pairs**, one
JSON object per line -- answer each line's `prompt` with fresh web research and
cite what you actually used. 117 are contact-border questions (same form
as rj1); 71 are NON-TOUCHING candidate pairs where the prompt asks the
defined-line and diagonal-adjacency questions -- read those prompts carefully.

**Research each pair fresh.** The prompts do NOT disclose any prior
classification - do not assume one exists.

Output `rj2_research_results.jsonl`: exactly one JSON object per input id
(188 lines), each echoing `id` unchanged plus every `response_schema`
field. Booleans must be real JSON booleans; enum values exactly as written;
`reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false
when uncertain. If a pair genuinely cannot be researched, emit
{"id": "...", "error": "..."} rather than inventing a verdict.
