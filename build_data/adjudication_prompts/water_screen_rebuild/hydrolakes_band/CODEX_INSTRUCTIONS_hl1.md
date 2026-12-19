# hl1 research pass - instructions for Codex

Same drill as rj2, nt2 and pr1. Input `hl1_research_input.jsonl`: **21 pairs**, one JSON
object per line -- answer each line's `prompt` with fresh web research and cite what
you actually used. All 21 are contact-border questions about borders that run partly
along a lake.

**Research each pair fresh.** The prompts do NOT disclose any prior
classification - do not assume one exists.

Output `hl1_research_results.jsonl` in this directory: exactly one JSON object per
input id (21 lines), each echoing `id` unchanged plus every `response_schema`
field. Booleans must be real JSON booleans; enum values exactly as written;
`reason` <= 120 words, non-empty; `sources` >= 1 URL. Default water_only=false
when uncertain. If a pair genuinely cannot be researched, emit
{"id": "...", "error": "..."} rather than inventing a verdict.
