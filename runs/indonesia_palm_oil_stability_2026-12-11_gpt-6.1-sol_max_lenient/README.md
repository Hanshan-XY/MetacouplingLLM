# Repeated runs of the palm oil analysis

Ten repeats of the analysis the paper describes in Section 4.2
(`../indonesia_palm_oil_2026-11-16_gpt-6.1-sol_max_lenient_full-extraction/`), and
the script that computes the numbers in Section 4.4, Fig. 3 and Supplementary
Tables S1–S4 from them.

## The runs

Each run answers "Impact of palm oil production and exports in Indonesia on
sustainability" with the settings of the Section 4.2 run: gpt-6.1-sol at `"max"`
reasoning effort, OpenAI's native web search (25 results), the bundled literature
corpus (eight passages, at most five per paper), de facto borders, the lenient
coupling standard, maritime adjacency and the automatic map. They were made with
`run_one.py` on metacouplingllm 0.3.0 (commit 659df68, recorded in each trace),
runs 01, 03, 05, 07, 08 and 10 on 11 December 2026 and runs 11–14 on 12 December
2026 (UTC); every response was served by gpt-6.1-sol.

| Path | Contents |
|---|---|
| `run_XX/turn1/` | The run's trace: configuration, web results, web evidence, literature passages, every model call, the parsed analysis, map data, printed report and map (see its `README.md`) |
| `run_XX/served_models.json` | Every OpenAI response: the model requested and the model that answered, with times |
| `run_XX/summary.json` | Wall-clock time, tokens and the models that answered |
| `reparsed/run_XX/turn1/06_parsed_analysis.md` | The run's analysis parsed again by the 0.3.1 parser (`reparse.py`, no model calls) |
| `stability_tables.py` | Computes every number in Section 4.4, Fig. 3 and Tables S1–S4 |
| `stability_tables.md` | Its output |

The 0.3.1 parser keeps a candidate spillover system under a heading such as
"**Spillover System — candidate, not confirmed: Malaysia**" apart from the system
before it. The 0.3.0 parser, which the runs used, read such a heading as part of
the previous system, so the tables use the analyses in `reparsed/`.

## Reproducing the tables

```
pip install "metacouplingllm==0.3.1"
cd runs/indonesia_palm_oil_stability_2026-12-11_gpt-6.1-sol_max_lenient
python -X utf8 stability_tables.py
```

The script makes no model calls. It compares the specific causes, effects and
agents with a local embedding model (BAAI/bge-base-en-v1.5 through fastembed, a
dependency of the package), which fastembed downloads on first use. It writes
`stability_tables.md`:

| Section of `stability_tables.md` | Paper |
|---|---|
| Evidence retrieval | Section 4.4; Fig. 3a; Table S2 Panel A |
| Systems | Section 4.4; Fig. 3a; Table S2 Panel A |
| Flow categories, agent categories and mapped flows | Table S2 Panels B and C |
| Agreement with Section 4.2 and among the repeats | Section 4.4; Fig. 3b; Table S1 |
| Mean match rate by cosine similarity threshold | Section 4.4; Table S4 |
| Recurrence of analytical points | Section 4.4; Fig. 3c; Table S3 |

Table S3 Panel B summarises, in shorter words, the representative item the script
lists for each point.

To re-parse the runs, check out v0.3.0 and v0.3.1 side by side and run, from this
folder, with the 0.3.1 `src` on `PYTHONPATH`:

```
python -X utf8 reparse.py <v0.3.1>/src <v0.3.0>/src reparsed run_01 run_03 run_05 run_07 run_08 run_10 run_11 run_12 run_13 run_14
```

The 0.3.0 parser is needed only where the map follows the analysis's systems
(run_11's map countries).

## A new repeat

`python -X utf8 run_one.py <new_run_dir>` makes one more run with the same
settings. It needs an OpenAI API key (`OPENAI_API_KEY`, or the repository's `.env`)
and access to gpt-6.1-sol, and it costs API credits. Its results will differ from
these runs: the model samples its answer, and the web search returns what is
online at the time.
