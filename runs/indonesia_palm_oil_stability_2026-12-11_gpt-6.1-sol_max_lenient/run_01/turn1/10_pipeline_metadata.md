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
| 1 | main_analysis | 27887 | 20281 | 48168 | 546.5 |
| 2 | map_extraction | 12447 | 3170 | 15617 | 62.87 |
| 3 | abstract | 9698 | 3869 | 13567 | 74.84 |
| **TOTAL** | — | **50032** | **27320** | **77352** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 1793.34 |
| `sum_of_llm_call_s` | 684.21 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1109.13 |
