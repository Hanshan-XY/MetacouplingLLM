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
| 1 | main_analysis | 27570 | 19086 | 46656 | 437.16 |
| 2 | map_extraction | 11944 | 5029 | 16973 | 467.99 |
| 3 | abstract | 9842 | 3532 | 13374 | 69.12 |
| **TOTAL** | — | **49356** | **27647** | **77003** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 2346.83 |
| `sum_of_llm_call_s` | 974.27 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 1372.56 |
