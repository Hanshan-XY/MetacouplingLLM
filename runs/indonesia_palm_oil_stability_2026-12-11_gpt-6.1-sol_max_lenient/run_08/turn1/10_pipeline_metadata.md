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
| 1 | main_analysis | 27415 | 18955 | 46370 | 446.55 |
| 2 | map_extraction | 11604 | 3671 | 15275 | 75.09 |
| 3 | abstract | 9560 | 4340 | 13900 | 78.63 |
| **TOTAL** | — | **48579** | **26966** | **75545** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 1846.67 |
| `sum_of_llm_call_s` | 600.27 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1246.4 |
