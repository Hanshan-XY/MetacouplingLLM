# ca1 research pass - instructions for Codex

Research pass 1 of 2 on the fixed crossings of the database's water-only borders. Inputs: `ca1_research_input_b1.jsonl` (**202 pairs**), `ca1_research_input_b2.jsonl` (**201 pairs**), `ca1_research_input_b3.jsonl` (**201 pairs**), `ca1_research_input_b4.jsonl` (**201 pairs**); one JSON object
per line (`id`, `prompt`, `response_schema`, `batch`) -- answer each line's `prompt` with fresh web research and cite
what you actually used. Each prompt gives the pair, the water along its border and what OpenStreetMap shows near it,
then asks one question: is there a fixed crossing on the shared limit between the two units?

**Research each pair fresh.** No prompt discloses a prior classification - do not assume one exists. Work from the
prompts and the web only: do not open any other file in this folder or the repository.

RUBRIC: (1) A fixed crossing = a road or rail bridge, causeway, culverted public road, dam-top road, or tunnel that is structurally complete and open to traffic, lying in BOTH units (crossing the water on the shared limit, not on a reach inside one unit). Ferries, fords and footbridges never count; under-construction and proposed structures never count; a completed bridge on a politically closed border DOES count (the flag is structural). On very wide lakes and sea-like reservoirs a 'no' is expected; on small streams a numbered road that crosses the stream on the unit line is a crossing even if OpenStreetMap maps no bridge way there. Dam-top roads count and are easy to miss on reservoirs. (2) Prefer official/authoritative geography (boundary treaties, IBS studies, national mapping agencies, UN/OCHA maps, established encyclopedic sources). An OSM-only absence proves nothing: OSM and the World Bank polygons are independently digitized datasets. (3) Default to has_fixed_crossing=no when uncertain, and say so in `reason`.

Outputs `ca1_research_results_b1.jsonl`, `ca1_research_results_b2.jsonl`, `ca1_research_results_b3.jsonl`, `ca1_research_results_b4.jsonl`, in this directory: exactly one JSON object per input id, echoing `id` unchanged plus every
`response_schema` field: has_fixed_crossing ("yes" or "no" -- never "unknown"), structure, location (road/rail +
approx lat,lon -- REQUIRED for a "yes", it is tested against the border geometry), in_both_units, open_to_traffic,
confidence ("high"|"medium"|"low"), reason, sources. Booleans must be real JSON booleans; enum values exactly as
written; `reason` <= 120 words, non-empty; `sources` >= 1 URL. Default to "no" when uncertain and say so in `reason`.
