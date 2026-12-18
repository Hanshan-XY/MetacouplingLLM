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
| 1 | main_analysis | 27803 | 18169 | 45972 | 458.75 |
| 2 | map_extraction | 11709 | 2473 | 14182 | 50.42 |
| 3 | abstract | 9280 | 4880 | 14160 | 87.99 |
| **TOTAL** | — | **48792** | **25522** | **74314** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 1684.79 |
| `sum_of_llm_call_s` | 597.16 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1087.63 |
