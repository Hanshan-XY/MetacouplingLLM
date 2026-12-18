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
| 1 | main_analysis | 27770 | 25000 | 52770 | 653.5 |
| 2 | map_extraction | 12561 | 3470 | 16031 | 78.28 |
| 3 | abstract | 10178 | 2725 | 12903 | 47.69 |
| **TOTAL** | — | **50509** | **31195** | **81704** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 2019.16 |
| `sum_of_llm_call_s` | 779.47 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1239.69 |
