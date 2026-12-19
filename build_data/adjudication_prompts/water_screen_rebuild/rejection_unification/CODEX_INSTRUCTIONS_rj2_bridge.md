# rj2 bridge recheck - instructions for Codex

Layer 3 (adversarial recheck of disagreements) of the four-layer fixed-crossing
pipeline, for 6 domestic river borders accepted as water-only in rj2. Input
`rj2_bridge_recheck_input.jsonl`: **6 pairs**, one JSON object per line. Each
line's `prompt` states the specific conflict between the OpenStreetMap Overpass
screen (`osm_screen`) and the two AI passes (`research`, `judge`) and asks a
precise question. Answer with fresh web research and cite what you used.

A **fixed crossing** = a road or rail bridge, causeway, dam-top road, or tunnel
that is structurally complete and open to traffic, lying in BOTH units (i.e.
crossing the river on the shared limit, not on a reach inside one unit).
Ferries never count; under-construction structures never count; footbridges
and cable crossings never count.

Output `rj2_bridge_recheck_results.jsonl`: exactly one JSON object per input id
(6 lines), echoing `id` plus every `response_schema` field: has_fixed_crossing
("yes"|"no"|"unknown"), structure, location, in_both_units (JSON boolean),
open_to_traffic (JSON boolean), confidence, reason (<=120 words), sources
(>=1 URL). Default to "no" when uncertain and say why.
