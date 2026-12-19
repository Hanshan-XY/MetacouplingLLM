# pr1 research pass - instructions for Codex

Same drill as rj2 and nt2. Input `pr1_research_input.jsonl`: **9 pairs**, one JSON
object per line -- answer each line's `prompt` with fresh web research and cite what
you actually used. 8 are contact-border questions (same form as rj2); 1 is a
NON-TOUCHING candidate pair where the prompt asks the defined-line and
diagonal-adjacency questions -- read that prompt carefully.

**Research each pair fresh.** The prompts do NOT disclose any prior
classification - do not assume one exists.

Output `pr1_research_results.jsonl` in this directory: exactly one JSON object per
input id (9 lines), each echoing `id` unchanged plus every `response_schema`
field. Booleans must be real JSON booleans; enum values exactly as written;
`reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false
when uncertain. If a pair genuinely cannot be researched, emit
{"id": "...", "error": "..."} rather than inventing a verdict.
