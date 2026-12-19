# Adjudication prompts

The prompts sent to the models that adjudicated candidate water-only borders and fixed crossings
for the adjacency database (paper Section 3.3 and Supplementary Note S2), copied from the campaign
folders under `build_data/` with their relative paths.

- `CODEX_INSTRUCTIONS_*.md`: instructions for the research pass, run with OpenAI's GPT-5.6 Sol as a
  web-enabled agent in the Codex app;
- `*research_input*.jsonl`: the exact research prompts, one JSON object per pair (`prompt`, and the
  `response_schema` the answer must follow);
- `*.wf.js`: the workflows of the judgment pass (Claude Sonnet 5) and of the July 2026 crossing checks;
  each holds the prompt text and the per-pair inputs.

Each folder is a campaign; the dates are the files' modification dates. Campaigns that later ones
superseded are kept as records. Which campaign set each shipped row is recorded in
`src/metacouplingllm/data/PROVENANCE.md` and in the `source` column of
`src/metacouplingllm/data/water_classification_pairs.csv`.

| Campaign folder | Files | Dates |
|---|---|---|
| `water_screen_rebuild/codex_handoff/` | `codex_research_input.jsonl`, `judge_b1.wf.js`, `judge_b2.wf.js`, `judge_b2_rerun.wf.js`, `judge_b3b4.wf.js`, `judge_b5b6.wf.js`, `judge_holds20km.wf.js` | 2026-07-10 to 2026-07-16 |
| `water_screen_rebuild/verdicts/` | `bridge_b1.wf.js`, `bridge_b1c2.wf.js`, `bridge_b2.wf.js`, `bridge_b2rerun.wf.js`, `bridge_b3b6.wf.js`, `bridge_holds20km.wf.js`, `bridge_valfix.wf.js`, `coords_b1.wf.js`, `coords_b2.wf.js`, `coords_b2rerun.wf.js`, `coords_b3b6.wf.js`, `disambig_b2.wf.js`, `disambig_b2rerun.wf.js`, `disambig_b3b6.wf.js`, `recheck_b1.wf.js`, `recheck_b1c2.wf.js`, `recheck_b2.wf.js`, `recheck_b2rerun.wf.js`, `recheck_b3b6.wf.js`, `recheck_holds20km.wf.js`, `verify_b2.wf.js` | 2026-07-10 to 2026-07-17 |
| `water_screen_rebuild/river_unification/` | `codex_research_input.jsonl`, `judge_ru1.wf.js` | 2026-07-20 |
| `water_screen_rebuild/river_gap_fold/` | `codex_research_input.jsonl` | 2026-07-22 |
| `water_screen_rebuild/water_unification/` | `CODEX_INSTRUCTIONS_wu2.md`, `codex_research_input.jsonl`, `judge_wu1.wf.js`, `wu2_research_input.jsonl` | 2026-07-24 to 2026-07-25 |
| `water_screen_rebuild/hydro_fold/` | `newcand_research_input.jsonl` | 2026-07-31 |
| `water_screen_rebuild/rejection_unification/` | `CODEX_INSTRUCTIONS_rj1.md`, `CODEX_INSTRUCTIONS_rj2.md`, `CODEX_INSTRUCTIONS_rj2_bridge.md`, `judge_rj1.wf.js`, `judge_rj2.wf.js`, `rj1_research_input.jsonl`, `rj2_research_input.jsonl` | 2026-08-31 to 2026-09-02 |
| `water_screen_rebuild/corridor_census_v2/` | `CODEX_INSTRUCTIONS_nt2.md`, `CODEX_INSTRUCTIONS_nt3.md`, `CODEX_INSTRUCTIONS_nt4.md`, `judge_nt2.wf.js`, `judge_nt3.wf.js`, `judge_nt4.wf.js`, `nt2_research_input.jsonl`, `nt3_research_input.jsonl`, `nt4_research_input.jsonl` | 2026-09-10 to 2026-09-20 |
| `water_screen_rebuild/domestic_creek/` | `CODEX_INSTRUCTIONS_dc1.md`, `CODEX_INSTRUCTIONS_dc1_bridge.md`, `dc1_research_input_b1.jsonl`, `dc1_research_input_b2.jsonl`, `judge_dc1_b1.wf.js`, `judge_dc1_b2.wf.js` | 2026-09-11 to 2026-09-14 |
| `water_screen_rebuild/bridge_unification/` | `CODEX_INSTRUCTIONS_bu1_bridge.md`, `CODEX_INSTRUCTIONS_wc1_bridge.md` | 2026-09-15 to 2026-09-20 |
| `water_screen_rebuild/pilot_readjudication/` | `CODEX_INSTRUCTIONS_pr1.md`, `judge_pr1.wf.js`, `pr1_research_input.jsonl` | 2026-09-18 |
| `water_screen_rebuild/hydrolakes_band/` | `CODEX_INSTRUCTIONS_hl1.md`, `hl1_research_input.jsonl`, `judge_hl1.wf.js` | 2026-09-19 |
| `sliver_readjudication/` | `CODEX_INSTRUCTIONS_sr1.md`, `judge_sr1.wf.js`, `sr1_research_input.jsonl` | 2026-09-20 |
| `geodesic_sampling/` | `CODEX_INSTRUCTIONS_gs1.md`, `gs1_research_input.jsonl`, `judge_gs1.wf.js` | 2026-09-21 |
| `arc_and_combined_screens/` | `ba1_research_input.jsonl`, `ba1r_research_input.jsonl`, `CODEX_INSTRUCTIONS_ba1.md`, `CODEX_INSTRUCTIONS_ba1r.md`, `judge_ba1.wf.js`, `judge_ba1r.wf.js` | 2026-09-22 |
| `geodesic_distances/` | `CODEX_INSTRUCTIONS_gd1.md`, `gd1_research_input.jsonl`, `judge_gd1_census.wf.js`, `judge_gd1_edges.wf.js` | 2026-09-23 |
| `water_screen_rebuild/crossing_width/` | `CODEX_INSTRUCTIONS_cw1_bridge.md` | 2026-09-24 |
| `water_screen_rebuild/rule_rejections/` | `CODEX_INSTRUCTIONS_mr1.md`, `judge_mr1_edges.wf.js`, `mr1_research_input.jsonl` | 2026-09-26 |
| `water_screen_rebuild/corridor_census_exact/` | `cc1_research_input.jsonl`, `CODEX_INSTRUCTIONS_cc1.md`, `judge_cc1.wf.js` | 2026-09-27 |
| `water_screen_rebuild/crossing_adjudication/` | `ca1_research_input_b1.jsonl`, `ca1_research_input_b2.jsonl`, `ca1_research_input_b3.jsonl`, `ca1_research_input_b4.jsonl`, `ca1_research_input_redo.jsonl`, `CODEX_INSTRUCTIONS_ca1.md`, `CODEX_INSTRUCTIONS_ca1_redo.md`, `judge_ca1_b1.wf.js`, `judge_ca1_b2.wf.js`, `judge_ca1_b3.wf.js`, `judge_ca1_b4.wf.js` | 2026-09-27 to 2026-09-28 |
| `water_screen_rebuild/july_rejections/` | `CODEX_INSTRUCTIONS_jr1_crossing.md`, `CODEX_INSTRUCTIONS_jr1_t2_crossing.md`, `jr1_crossing_research_input.jsonl`, `jr1_t2_crossing_research_input.jsonl`, `judge_crossing_jr1.wf.js`, `judge_crossing_jr1_t2.wf.js` | 2026-10-02 |
| `water_screen_rebuild/uniform_acceptance/` | `judge_crossing_ua1_t1.wf.js`, `judge_crossing_ua1_t2.wf.js`, `judge_ua1_b1.wf.js`, `judge_ua1_b2.wf.js`, `judge_ua1_web2_canary.wf.js`, `judge_ua1_web2_p1.wf.js`, `judge_ua1_web2_p2.wf.js`, `judge_ua1_web2_p3.wf.js`, `judge_ua1_web2c_p1.wf.js`, `judge_ua1_web2c_p2.wf.js`, `judge_ua1_web2c_p3.wf.js`, `judge_ua1_web_canary.wf.js`, `judge_ua1_web_p1.wf.js`, `judge_ua1_web_p2.wf.js`, `judge_ua1_web_p3.wf.js` | 2026-10-03 |
