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
| 1 | main_analysis | 27782 | 17611 | 45393 | 430.55 |
| 2 | map_extraction | 11521 | 5255 | 16776 | 295.96 |
| 3 | abstract | 9122 | 2509 | 11631 | 56.85 |
| **TOTAL** | — | **48425** | **25375** | **73800** | — |

## Wall-clock breakdown

| Key | Value |
|---|---|
| `total_wall_clock_s` | 2990.79 |
| `sum_of_llm_call_s` | 783.36 |
| `other_s (uncaptured web calls, retrieval, render, parsing)` | 2207.43 |
