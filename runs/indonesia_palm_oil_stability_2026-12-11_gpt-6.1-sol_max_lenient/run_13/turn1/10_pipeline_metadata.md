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
| 1 | main_analysis | 27886 | 24963 | 52849 | 557.48 |
| 2 | map_extraction | 12435 | 5057 | 17492 | 112.36 |
| 3 | abstract | 10205 | 4068 | 14273 | 72.58 |
| **TOTAL** | — | **50526** | **34088** | **84614** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 4073.9 |
| `sum_of_llm_call_s` | 742.42 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 3331.48 |
