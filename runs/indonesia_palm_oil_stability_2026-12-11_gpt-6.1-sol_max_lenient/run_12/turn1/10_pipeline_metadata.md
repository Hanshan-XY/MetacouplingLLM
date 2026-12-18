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
| 1 | main_analysis | 27892 | 23425 | 51317 | 580.31 |
| 2 | map_extraction | 11951 | 3874 | 15825 | 93.92 |
| 3 | abstract | 9850 | 3350 | 13200 | 56.9 |
| **TOTAL** | — | **49693** | **30649** | **80342** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 2319.92 |
| `sum_of_llm_call_s` | 731.13 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1588.79 |
