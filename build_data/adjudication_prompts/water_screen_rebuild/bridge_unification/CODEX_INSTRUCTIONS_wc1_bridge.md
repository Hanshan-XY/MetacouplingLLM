# wc1 bridge recheck - instructions for Codex

Layer 3 (adversarial recheck) of the four-layer fixed-crossing pipeline. Input
`wc1_recheck_input.jsonl` (**3 pairs**), one JSON object per line. Each
line's `prompt` states the specific conflict between the shipped flag, the class
of the OpenStreetMap ways behind it (`way_class`) and the row's record, and asks a
precise question. Answer with fresh web research and cite what you used.

A **fixed crossing** = a road or rail bridge, causeway, culverted public road,
dam-top road, or tunnel that is structurally complete and open to traffic, lying
in BOTH units (crossing the water on the shared limit, not on a reach inside one
unit). Ferries, fords and footbridges never count; under-construction and
proposed structures never count; a completed bridge on a politically closed border
DOES count (the flag is structural).

Output `wc1_recheck_results.jsonl` in this directory: exactly one JSON object per
input id, echoing `id` plus every `response_schema` field: has_fixed_crossing
("yes"|"no"|"unknown"), structure, location (road/rail + approx lat,lon --
REQUIRED for a "yes", it is tested against the border geometry), in_both_units
(JSON boolean), open_to_traffic (JSON boolean), confidence, reason (<=120 words),
sources (>=1 URL). Default to "no" when uncertain and say why.
