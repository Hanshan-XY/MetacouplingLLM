# sr1 research pass - instructions for Codex

Same drill as nt4, pr1 and the bridge rechecks. Input `sr1_research_input.jsonl`:
**14 strips across 13 host polygons** (one host carries two), one
JSON object per line -- answer the line's `prompt` with fresh web research and
cite what you actually used.

**Research each strip fresh.** The prompt discloses no prior classification - do
not assume one exists. Each strip is a real piece of land and the question is
which first-level unit administers it. Both answers are ordinary outcomes: a
narrow strip can be real territory of the host (a treaty right of way, a
river-bank rule, a special-status area) or the band between two renderings of
one boundary, whose land belongs to a neighbouring unit of the same country.

The coordinates in each prompt are points ON the strip. Geocode them, see what
is there, and check which unit independent sources place them in.

Output `sr1_research_results.jsonl` in this directory: exactly one JSON object
per input id (14 lines), echoing `id` unchanged plus every
`response_schema` field. `is_host_territory` must be a real JSON boolean;
`basis` exactly one of the listed values; `reason` <= 120 words, non-empty;
`sources` >= 1 URL; `settlements` a list, which may be empty if nothing is on
the strip - say so in `reason`. Use belongs_to = "unclear" with confidence =
"low" rather than inventing an attribution. If a strip genuinely cannot be
researched, emit {"id": "...", "error": "..."} rather than guessing.
