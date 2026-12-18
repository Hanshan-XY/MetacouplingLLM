# dc1 bridge recheck - instructions for Codex

Layer 3 (adversarial recheck of disagreements) of the four-layer fixed-crossing
pipeline, for 35 domestic small-stream borders accepted as water-only in dc1.
Input `dc1_bridge_recheck_input.jsonl`: **35 pairs**, one JSON object per line. Each
line's `prompt` states the specific conflict between the OpenStreetMap Overpass
screen (`osm_screen`) and the two AI passes (`research`, `judge`) and asks a
precise question. Answer with fresh web research and cite what you used.

A **fixed crossing** = a road or rail bridge, causeway, culverted public road,
dam-top road, or tunnel that is structurally complete and open to traffic,
lying in BOTH units (crossing the watercourse on the shared limit, not on a
reach inside one unit). Ferries, fords and footbridges never count;
under-construction structures never count. These are small streams: a
numbered road that crosses the stream on the district line is a crossing even
if OpenStreetMap maps no bridge way there.

Output `dc1_bridge_recheck_results.jsonl`: exactly one JSON object per input id
(35 lines), echoing `id` plus every `response_schema` field: has_fixed_crossing
("yes"|"no"|"unknown"), structure, location, in_both_units (JSON boolean),
open_to_traffic (JSON boolean), confidence, reason (<=120 words), sources
(>=1 URL). Default to "no" when uncertain and say why.
