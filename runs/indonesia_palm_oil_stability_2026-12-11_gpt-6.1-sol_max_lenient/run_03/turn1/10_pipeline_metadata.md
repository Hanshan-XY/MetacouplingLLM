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
| 1 | main_analysis | 27874 | 24256 | 52130 | 629.37 |
| 2 | map_extraction | 12378 | 3662 | 16040 | 75.32 |
| 3 | abstract | 9469 | 3883 | 13352 | 76.23 |
| **TOTAL** | — | **49721** | **31801** | **81522** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 2032.51 |
| `sum_of_llm_call_s` | 780.92 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1251.59 |
