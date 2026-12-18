# 10 — Pipeline metadata

## Map render

| Key | Value |
|---|---|
| `last_map_type` | country |
| `last_map_notice` | None |
| `result.map_present` | True |

## Token usage (per LLM call)

| Call | Label | Input | Output | Total | Duration (s) |
|---|---|---|---|---|---|
| 1 | main_analysis | 28442 | 16156 | 44598 | 427.56 |
| 2 | map_extraction | 12806 | 5091 | 17897 | 112.86 |
| 3 | abstract | 8927 | 3864 | 12791 | 69.52 |
| **TOTAL** | — | **50175** | **25111** | **75286** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 1854.94 |
| `sum_of_llm_call_s` | 609.94 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1245.0 |
