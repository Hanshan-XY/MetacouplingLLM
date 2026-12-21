# Changelog

All notable changes to the `MetacouplingLLM` package are documented in this
file. The format is loosely based on
[Keep a Changelog](https://keepachangelog.com/), and this project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Documentation

- **The README states the licence of the 202 paraphrased summaries in the RAG
  corpus.** The MIT licence covers them, like the package's other data files,
  but not the papers they describe. The `License` line in each summary gives
  the licence recorded for its source paper.

## [0.3.3] — 2026-12-20

A patch release with three corrections to the subnational (ADM1) adjacency
data, found by a second validation sample: Cuvette–Plateaux has a fixed
crossing, Kelantan–Narathiwat is an ordinary land border instead of a
water-only one, and Hiroshima–Kagawa are not adjacent. Default lookups
now hold 8,445 ADM1 pairs (8,461 with `de_facto_borders=True`); country
pairs are unchanged. The plan, scripts and results of the validation are
in the repository, and the maps' legends no longer list the grey
background. No documented API changes.

### Changed

- **The maps' legends no longer list the grey background.** The country
  and ADM1 maps drop the "Not in the analysis" entry; countries and
  regions outside the analysis keep their grey color, and the legend keys
  only the coupling categories, the disputed areas and the flows.
- **Three ADM1 corrections from the validation sample of December 2026**
  (maintainer rulings of 2026-12-20; `docs/VALIDATION_STUDY_2026-12.md`):
  Cuvette–Plateaux (COG003↔COG009) has a fixed crossing, the RN2 bridge over
  the Alima at Oyo, which the location test had missed because the World
  Bank line runs about 1.1 km off the river there; Kelantan–Narathiwat
  (MYS003↔THA032) is no longer water-only, the boundary following a
  watershed west of the Golok's source; and Hiroshima–Kagawa (JPN007↔JPN016),
  which meet only across the sea area of Kagawa's polygon, joins the
  denylist (`docs/FUTURE_EDGE_AUDITS.md` #21). ADM1 edges 8,462 → 8,461
  (default lookups 8,446 → 8,445); water-only pairs 824 → 823, 388 with a
  fixed crossing and 435 without; moderate and stringent unchanged (8,026 and
  7,638; 8,010 and 7,622 by default); ADM0 unchanged.

### Added

- **The validation sample of December 2026**: the plan
  (`docs/VALIDATION_SAMPLING_PLAN_2026-12.md`), its sampler and scorer
  (`scripts/draw_validation_sample_2026_12.py`,
  `scripts/analyze_validation_2026_12.py`) and the results
  (`docs/VALIDATION_STUDY_2026-12.md`): the precision of the fixed-crossing
  flags closed without the maintainer (25/25 confirmed crossings right; 1 of
  25 confirmed no-crossings missed one), no missed water-only border among 49
  rated borders no screen nominated, and the second rater's agreement with
  the maintainer's decisions (19/20; κ = 0.880 over 50 rows with the July
  study's).

## [0.3.2] — 2026-12-18

A patch release that changes one default: `de_facto_borders` is now
`False`, so adjacency lookups, the prompt hint, the validation block and
the maps follow the World Bank's standard boundaries unless
`de_facto_borders=True` asks for the disputed-territory overlay. Code that
relied on the overlay without asking for it should now pass
`de_facto_borders=True`. The country map's legend names the focal system
and its partners and colours spillover systems, the fishing example gains
its sensitivity analyses, and the repository holds the adjudication
prompts of the adjacency database. The bundled data files are those of
0.3.1; only the text of `PROVENANCE.md` changed.

### Changed

- **`de_facto_borders` defaults to `False`.** Every adjacency lookup, the
  prompt hint, the validation block, `build_adjacency`, the maps and
  `MetacouplingAssistant` now use the World Bank's standard boundaries
  unless `de_facto_borders=True` asks for the disputed-territory overlay,
  so that default results do not depend on an assignment of disputed
  areas. The default views hold 323 / 318 / 304 country pairs (lenient /
  moderate / stringent; 578 / 575 / 562 with maritime adjacency, whose
  three pairs that meet only through the waters of disputed areas need the
  overlay) and 8,446 / 8,010 / 7,622 ADM1 pairs; with the overlay they are
  326 / 321 / 307, 583 / 580 / 567 and 8,462 / 8,026 / 7,638, as before.
  The shipped data files are unchanged. The fishing example and the palm
  oil run script pass `de_facto_borders=True` explicitly, so their results
  are unchanged. The docs give the new default and both sets of counts.
- **The country map names the focal system and its partners, colours
  spillover systems, and keeps a bloc's arrows apart from a non-member's.**
  The legend reads "Focal system", "Pericoupled systems", "Telecoupled
  systems", "Spillover systems" (only when the map has one) and "Not in the
  analysis" (was "NA"); the ADM1 map's legend reads "Focal region",
  "Pericoupled regions", "Telecoupled regions" and "Not in the analysis".
  `plot_analysis_map(..., spillover_countries=...)` colours those countries
  light lavender (`CouplingColors.spillover`) unless they are the focal
  country or a partner, and the automatic map passes the map-data
  extraction's spillover countries, which it used to leave grey. When a
  bloc's arrow anchor lies near a non-member partner's (the European Union's
  next to Switzerland's), the bloc's arrows end at the member country
  nearest the bloc's centre that is far enough away. Four new tests.

### Added

- **The fishing example's sensitivity analyses** (paper Supplementary
  Tables S6–S8 and Figs. S1–S2): `04_sensitivity.py` compares maritime
  adjacency on and off and recomputes the concentration indicators without
  the fishing nations that hold less than 1% or 5% of an EEZ's catch of a
  coupling type; `05_decades.py` computes the indicators by decade from
  Carlson et al.'s yearly tables (checked to sum to the pinned edge table);
  `06_supplementary_figures.py` draws the figures. Their outputs are in
  `examples/fishing_eez/outputs/`.
- **The adjudication prompts** of the adjacency database
  (`build_data/adjudication_prompts/`, paper Supplementary Note S2): the
  research instructions, the exact research prompts and the judgment
  workflows of every campaign, with an index.

### Documentation

- The literature corpus is described as assembled from Web of Science and
  Scopus searches (MANUAL §9). The repeated palm oil runs' README and
  tables refer to the paper's renumbered Supplementary Tables S2–S5.

## [0.3.1] — 2026-12-18

A patch release: a candidate spillover system under a heading such as
"Spillover System — candidate: Malaysia" is parsed as its own system,
the Anthropic web search retries a dropped stream with anthropic 2.x, and
the repository holds ten repeated runs of the paper's palm oil analysis
with the script behind its Section 4.4. No documented API changes, and the
bundled data are those of 0.3.0.

### Added

- **Ten repeated runs of the palm oil analysis, and the script behind
  the paper's Section 4.4.**
  `runs/indonesia_palm_oil_stability_2026-12-11_gpt-6.1-sol_max_lenient/`
  holds ten repeats of the run the paper describes, made with the same
  query, model, effort and settings on 0.3.0 (`run_one.py`), each with
  its full trace and a record of the model that served every response;
  the runs' analyses re-parsed with this release's parser (`reparse.py`,
  no model calls); and `stability_tables.py`, which computes every number
  in Section 4.4, Fig. 3 and Supplementary Tables S1–S4 from them,
  comparing specific causes, effects and agents with the local
  bge-base-en-v1.5 embedding model. Its output is `stability_tables.md`.

### Fixed

- **A system heading that gives an evidence status after a dash opens
  its own system.** gpt-6.1-sol sometimes heads a spillover system
  "**Spillover System — candidate, not confirmed: Malaysia**" or
  "**Spillover System — provisional**: Malaysia’s palm oil production
  landscapes". A word after a dash opened a scope only when it was
  "adjacent" or "distant" (#169), so such a heading was read as a line
  of the system above it: the spillover system's subsystem lines
  overwrote that system's fields, and its country took that system's
  role. In 5 of 10 repeated runs of the Indonesian palm oil query, the
  printed report showed Malaysia's subsystems and geographic scope under
  Japan, the European Union or the United States; in 3 of them the
  validation block warned that Malaysia was placed only in the
  telecoupling section, and in 1 the map drew Malaysia as a receiving
  country although the map-data extraction had named it a spillover
  country. A dash may now also introduce an evidence-status word
  (candidate, provisional, potential, possible, plausible, probable,
  likely, proposed, hypothetical, hypothesized, tentative, unconfirmed,
  speculative or suspected). The status is kept as written, as
  "(candidate)" in parentheses already was, so the report labels the
  system "Spillover System (candidate, not confirmed)". A name after a
  dash ("Sending System — Brazil") is still not read as a scope. Six new
  tests (suite 2,343).
- **A dropped Anthropic web-search stream is retried with anthropic
  2.x.** The retry's transient errors were anthropic's
  `APIConnectionError` and httpx's `ReadError` and
  `RemoteProtocolError`, imported together. anthropic 2.x streams over
  httpx2, whose errors are other classes, and does not install httpx:
  where httpx was missing, the import failed and the retry caught only
  `OSError`; where it was present, httpx2's errors were not among the
  transient ones. They are now the SDK's connection error plus the read
  and protocol errors of whichever of httpx2 and httpx imports. CI's
  Python 3.11–3.13 jobs, which no longer get httpx, failed the two retry
  tests that imported it; they now raise the installed SDK's transport
  error, and a new test retries a dropped stream with httpx unavailable
  (suite 2,344).

## [0.3.0] — 2026-11-18

A feature release: countries can be adjacent at sea, every administrative
border counts as adjacency by default, OpenAI models reason at a chosen
effort, and the validation block, the automatic map and the printed report
follow the analysis more closely. The default `coupling_standard` changes
from `"moderate"` to `"lenient"`; no documented API is removed or renamed.

Highlights:

- **Maritime adjacency for countries**: with `maritime_adjacency=True`
  (default `False`), two countries are also adjacent when their waters
  share a boundary in the Marine Regions Maritime Boundaries Geodatabase
  (version 12; CC BY 4.0): 387 country pairs, 257 of them not adjacent on
  land. The country lookups and maps, `build_adjacency(level="adm0")`, the
  prompt hint and the validation block take the toggle, and the hint and
  the block say when a pair is adjacent only at sea.
- **Every administrative border counts by default**: the default
  `coupling_standard` is `"lenient"`, so units that meet only across a
  river or lake are pericoupled whether or not a bridge links them, and
  the default views are the full databases (8,462 ADM1 pairs and 326
  country pairs; 8,026 and 321 under the former `"moderate"` default).
  `"moderate"` and `"stringent"` are unchanged.
- **OpenAI reasoning effort and GPT-6 models**:
  `OpenAIAdapter(..., reasoning_effort=...)` sets the effort of every call,
  native web search included, through the Responses API, which takes
  gpt-6.1-sol's `"max"`; these requests run in background mode, so the
  SDK's 10-minute read timeout does not cut off a long one. Run traces
  record the effort and the adjacency settings.
- **The validation block follows the analysis**: it anchors on the focal
  system's country, names a partner placed only in the coupling section
  its database verdict contradicts, compares its verdicts with the
  coupling sections the analysis holds (in the country and the ADM1
  notes), finds a bloc named before a spaced dash, says when it finds no
  country besides the focal one, and reads the adjectives of small states
  ("Sri Lankan", "Bahamian", "Fijian").
- **The automatic map draws what the analysis says**: the map-data
  extraction reads every system and flow (it kept the first two systems
  of each role and the first eight flows), a flow from a supranational
  bloc such as the EU's payments to Indonesia is drawn, and the map
  follows the analysis's focal country and partners.
- **Inline web markers are the model's own citations**: the printed report
  no longer adds a web source's marker to lines that only share keywords
  with its summary.
- **Examples and documentation**: the committed example run is an
  Indonesian palm-oil analysis by gpt-6.1-sol at `"max"` effort under the
  lenient standard; the fishing example labels every flow with the
  package's country database (Carlson et al.'s label for 97.3% of their
  adjacent and distant flows) and places all 280 EEZs in a region; MANUAL
  §16 writes the indicator formulas in the paper's notation.

### Added

- **The validation block names a partner placed in the wrong coupling
  section.** The country check compared coupling types only: it warned
  when the database found an adjacent partner but the analysis had no
  pericoupling section, or found only distant partners but the analysis
  had no telecoupling section. A partner in the wrong section passed
  whenever the other section existed, so an Indonesia analysis naming
  India only under telecoupling, with Malaysia under pericoupling, was
  reported consistent. The check now also reads which sections' systems
  (spillover systems aside) name each partner country or bloc. A partner
  named only in the section its database verdict contradicts gets a
  sentence in the Note, after the coupling-type warning when that fires
  too, and the Note ends with "Consider revising.": "The analysis places
  Indonesia (IDN) ↔ India (IND) (at sea) only in its telecoupling
  section, but the database classifies the pair as pericoupled." A
  partner named in both sections is not judged, and the
  subnational check, which finds regions anywhere in the text, still
  compares coupling types only. Across 60 saved analyses (29 traced runs
  and 31 A/B examples) the check reads 171 partners: 166 are named only
  in the section their verdict implies, 5 in both sections and none only
  in the other one, so no Note changes. Eight new tests (suite
  2,336).
- **`OpenAIAdapter(..., reasoning_effort=...)` and GPT-6 models.** The
  effort applies to every call the assistant makes, its native OpenAI web
  search included. With an effort, the adapter sends its requests through
  the Responses API, which takes every effort a model offers: Chat
  Completions accepts gpt-6.1-sol's efforts only up to `"xhigh"`, Responses
  takes `"max"`. While a model reasons, no `temperature` is sent (the API
  rejects it), and none of the package's output limits, which are sized
  for the visible answer (8,192 tokens for the structured web extraction
  and the map extraction, 4,096 for the abstract, 1,000 per web result
  with a 12,000 floor): OpenAI counts reasoning tokens against them, so
  the model's own maximum applies (128,000 tokens for gpt-6.1-sol). From
  `"high"` effort up, the web search sets `return_token_budget` to
  `"unlimited"`, as OpenAI's web search guide advises for high-effort
  research that reads many pages, and a response that ends incomplete is
  logged as a warning.
  These requests, the web search's included, run in OpenAI's background
  mode, polled until they finish, so a long one (a `"max"` effort, a
  25-result web search) is not cut off by the openai SDK's 10-minute read
  timeout, which resends the whole request; a response that fails on a
  rate limit is retried, since the SDK's own retries see only HTTP 429s,
  and an interrupted wait cancels the response. Without an effort, Chat Completions is used as before;
  GPT-6 models, which reason by default, get neither `temperature` nor a
  cap there, and their web search sends no ceiling. Run traces
  record the reasoning effort and the adjacency settings
  (`de_facto_borders`, `coupling_standard`, `maritime_adjacency`), and
  `scripts/trace_pipeline.py` takes the effort and the adjacency settings as
  constants. Twenty-five new tests in `tests/test_gpt6_reasoning.py`, and
  the docs check compiles one more MANUAL example (suite 2,300).
- **Maritime adjacency for countries (`maritime_adjacency`, default
  `False`).** The country lookups (`lookup_pericoupling`, `is_pericoupled`,
  `get_pericoupled_neighbors`), the two country map functions,
  `build_adjacency(level="adm0")`, `PromptBuilder` and
  `MetacouplingAssistant` (its country hint, country validation and country
  map) take a new toggle: with `True`, two countries are also adjacent when
  their waters share a maritime boundary in the Maritime Boundaries
  Geodatabase of the Flanders Marine Institute (Marine Regions, version 12;
  CC BY 4.0). The new table `data/maritime_adjacency_pairs.csv` holds 387
  country pairs, 257 of them not adjacent on land, so the default country
  view grows from 326 to 583 pairs (578 with `de_facto_borders=False`,
  which drops the three pairs joined only through a disputed tract's
  waters). Every boundary line counts, whatever its legal status; an area
  that several countries claim, or manage jointly, borders each of them;
  territories count as the units of the ADM0 database (a claim coded by its
  claimant's country as the unit the World Bank draws the claimed island
  in), and disputed tracts as the administrators the land database assigns
  them. The default is
  `False` because most metacoupling studies define adjacency on land. With
  it on, the prompt hint and the validation block say when a pair is
  adjacent only at sea ("adjacent at sea: their waters share a maritime
  boundary" in the hint, "(at sea)" after a neighbour or partner). The
  ADM1 functions do not take the toggle, and
  `build_adjacency(level="adm1", maritime_adjacency=True)` raises a
  `ValueError`. Built by `scripts/build_maritime_adjacency.py` from two
  SHA-256-pinned attribute tables, which ship unmodified in
  `build_data/marine_regions/` (`.gitattributes` keeps their bytes exact),
  so `python scripts/build_maritime_adjacency.py --check` reproduces the
  table offline; see `docs/METHODS_adjacency.md` §11.
  New tests in `tests/test_maritime_adjacency.py` (suite 2,198).

### Changed

- **The MANUAL writes the indicator formulas in the paper's notation.**
  §16 put the coupling type in a subscript (`F_{ic}`, `HHI_{ic}`,
  `n_{ic}`) everywhere except the partner flow `f_{ij}^{c}`, and wrote MFE
  with shares `s_c` that it defined only as one of IFS, PFS and TFS. It now
  puts the type in a superscript throughout, as the paper does (`F_i^c`,
  `HHI_i^c`, `MFCI_i^c`, `ENP_i^c`, `n_i^c`), defines the flow share
  `MFS_i^c = F_i^c / F_i` with `IFS_i = MFS_i^I` and so on, names the
  coupling types I, P and T, maps the symbols to the output columns, and
  states that ENP, like MFCI, is NaN when a coupling type has no flow. The
  flow-share and MFCI docstrings in `indicators/core.py` and the indicator
  helper's prompt use the same symbols. On GitHub the MFE sum also lost
  its braces and showed commas for its thin spaces, because Markdown
  removes a backslash before punctuation such as `{` or `,` before the math
  is rendered; the set is now written with `\lbrace` and `\rbrace`. GitHub
  also left `type-$c$` unrendered, dollar signs included, because math
  that follows a hyphen is not recognised; it now reads `type-*c*`. No
  computed value changes.
- **The printed report's inline web markers are the model's own
  citations.** `result.formatted` also received markers from
  `annotate_web_citations`, which appends a web source's `[T1:Wn]` to any
  line sharing at least three keywords with the source's title and summary,
  if they make up at least a quarter of the line's keywords, without
  reading what the line claims. In the committed Indonesia run it added 435
  of the 493 web markers in the report body: 22 on one heading, "Indonesia —
  palm oil", and every marker of the five sources the model did not cite,
  none of whose findings the analysis uses. The report no longer calls it.
  Replayed through the pipeline, that run's recorded response now gives the
  report body the model's 58 markers, citing 20 of the 25 sources, and the
  `WEB SOURCES` block still lists all 25. The Markdown and Word exports read
  the parsed analysis and never carried the added markers.
  `annotate_web_citations` stays exported. New test in `tests/test_core.py`
  (suite 2,337).
- **The fishing example places all 280 EEZs in a region.** Its regions come
  from Carlson et al.'s Table S16, which lists only the 168 nations with World
  Bank GDP values because it held their GDP correlations. Four EEZs whose
  nation it lacks (27.11 Mt, 0.47% of the catch) therefore had no region and
  were left out of the regional tables, the paper's Tables 4 and 5, although
  the tables use none of the GDP values. `01_build_region_map.py` now places
  them the way the example places other EEZs: an overseas territory takes its
  administering country's region, the others the region of their location.
  Asia, Africa (West), Oceania and Europe (North) each gain one EEZ. Table 4's
  totals and shares change for those four regions; at two decimals, six cells
  of Table 5 change (Asia's PFCI, TFCI and ENP_T, Africa (West)'s ENP_T,
  Oceania's TFCI and ENP_T), while IFS, PFS, TFS and MFE and the order of the
  regions stay the same.
- **The committed example run uses the lenient coupling standard and the
  map extraction that reads the whole analysis.**
  `runs/indonesia_palm_oil_2026-11-16_gpt-6.1-sol_max_lenient_full-extraction/`
  replaces `runs/indonesia_palm_oil_2026-11-14_gpt-6.1-sol_max_builtin-trace/`
  (kept in git history) as the run the paper describes, and
  `scripts/trace_pipeline.py` sets `coupling_standard="lenient"`, the
  package default. The query, model, effort and every other setting are
  unchanged. The run's trace records commit b7f2eff, where the map-data
  extraction already received every system and flow of the analysis: 8 of
  8 sending systems, 8 of 8 receiving systems and 15 of 15 flows. Its map
  draws 18 arrows, the exports, payments and information flows between
  Indonesia and India, China, the European Union, the United States,
  Pakistan and Switzerland, among them the EU's payments to Indonesia.
  The replaced run's map had 13 arrows and no information flows. The
  coupling standard changes nothing for Indonesia, which has the same 11
  neighbours under all three standards; the different partners come from
  the model's sampling and the live web search.
- **The committed example run is an Indonesian palm-oil analysis by
  gpt-6.1-sol at `"max"` reasoning effort.**
  `runs/indonesia_palm_oil_2026-11-14_gpt-6.1-sol_max_builtin-trace/`
  replaces `runs/avocado_2026-06-16_gpt-5.5_builtin-trace/` (kept in git
  history) as the run the paper describes. It answers "Impact of palm oil
  production and exports in Indonesia on sustainability" with sea borders
  (`maritime_adjacency=True`), de facto borders and the `"moderate"`
  coupling standard, and its trace records commit 6a46d75.
  `scripts/trace_pipeline.py` now runs that query with that model, effort
  and adjacency settings.
- **The default `coupling_standard` is `"lenient"`: every administrative
  border counts as adjacency.** Units that meet only across a river or lake
  are now pericoupled under the default settings whether or not a bridge
  links them, so the default views are the full databases: 8,462 ADM1 pairs
  and 326 country pairs (8,026 and 321 under the former `"moderate"`
  default). Whether a fixed crossing exists does not reflect how connected
  the two sides of a river or lake are, so the crossing rule is no longer
  applied by default. `"moderate"` (a water-only pair needs a completed fixed
  crossing) and `"stringent"` (no water-only pair counts) are unchanged; pass
  either to `MetacouplingAssistant`, `PromptBuilder`, the lookups, the map
  functions or `build_adjacency`. Kinshasa and Brazzaville, DR Congo and the
  Central African Republic, and Ohio and Ontario across Lake Erie are now
  pericoupled by default, so the prompt hint, the validation block and the
  automatic map treat them as neighbours. Tests follow the new default
  (suite 2,172).
- **The fishing example labels every flow with the package's country
  database.** `examples/fishing_eez/` took its intracoupled, pericoupled and
  telecoupled labels from the tables of Carlson et al. (2020). Step 02 now
  gives each EEZ and fishing nation its country (`data/sau_country_codes.csv`)
  and labels each flow with `build_adjacency(level="adm0",
  maritime_adjacency=True)` and `classify_coupling`, counting borders on land
  and at sea. The database gives Carlson's label to 97.3% of their 5,486
  adjacent and distant flows, holding 97.4% of their catch
  (`outputs/carlson_comparison.csv`). Tables 4 and 5, the global figures and
  the yearly series are recomputed: the own and adjacent share of the catch
  is 88.4% (88.1% with Carlson's labels), and the telecoupled share peaks at
  0.203 in 1972 (0.216). The parser also leaves out five 2013 rows of Table
  S8's Clipperton Island block, which hold a number where the fishing
  nation's name belongs (2,315 t); they had entered the edge table as five
  fishing nations named by numbers.

### Fixed

- **The validation block finds a bloc named before a spaced dash.**
  Analyses name a system as "European Union — palm products"; the bloc
  detector behind the block's bloc line split names only at commas,
  semicolons, slashes, parentheses, "and" and arrows, so an analysis
  that names the EU only that way got no "↔ European Union" line. A dash
  with spaces around it (—, – or -) now splits the name too; a hyphen
  inside a word ("non-EU") does not. Four new tests (suite 2,328).
- **The map-data extraction reads every system and flow of the
  analysis.** Its summary of the analysis kept only the first two
  systems of each role and the first eight flows. An analysis lists its
  intracoupling and pericoupling systems and flows before its
  telecoupling ones, so the distant partners never reached the call: in
  the committed Indonesia run it saw 2 of 9 sending systems, 2 of 9
  receiving systems and 8 of 13 flows, none of them telecoupling. That
  summary named none of China, Pakistan, Bangladesh and the United
  States, and the EU only once, in the Malaysia spillover system's text,
  so the map's arrows to those partners rested on the web-result
  summaries, and the telecoupling information flow from foreign
  policymakers and buyers to Indonesian agencies and suppliers was never
  seen. The summary now sends every system and flow, each still capped
  in length (800 characters per system, 500 per flow description); for
  that run's analysis the call's request, not counting the web results,
  grows from 12,252 to 17,439 characters. One new test.
- **A flow from a supranational bloc is drawn on the map.** The map-data
  extraction prompt asks for each capital flow in reverse, from a
  receiving system to the focal country (rule 6), and lets the model name
  a union as a flow's target (rule 12), so a payment from the EU comes
  back as "European Union → Indonesia". The extraction kept a bloc only as
  a flow's target, so it dropped that payment, and the renderer could not
  start an arrow at a bloc, so the same flow from the web search drew
  nothing. The extraction now keeps a bloc as a flow's source under the
  guards a bloc target has (no member named on its own, the other
  endpoint not a member), and drops a flow from a bloc that holds the
  focal country or that it lists whole as a spillover system. On the map,
  such a flow starts at the bloc's anchor and is drawn only when the bloc
  is a partner and the flow ends at a country on the map or at another
  partner bloc. A bloc is a partner when the focal country or a
  receiving country sends a flow to it (a two-way flow counts in both
  directions) or the extraction kept a flow from it to the focal
  country, unless it holds the focal country, one of its members is a
  receiving country in its own right, or the extraction listed it as a
  spillover system; the map data records such blocs as
  `spillover_blocs`. Maps drawn from the analysis text,
  which have no map data to say which blocs are partners, give a
  web-sourced flow from a bloc no arrow. Each bloc on the map now gets its
  own fill, so a bloc with a member bordering the focal country no longer
  recolours another bloc, and the flows table of the Markdown and Word
  exports names a bloc endpoint instead of printing "None". Replaying the
  committed Indonesia run's map-data response through the fixed
  extraction gives 14 flows, its 13 and the EU's capital flow to
  Indonesia, and draws 14 arrows. Twenty-three new tests in
  `tests/test_core.py`, `tests/test_worldmap.py` and `tests/test_output.py`.
- **A country's name is no longer read as its namesake region.** The
  subnational-region scan behind the validation block's "Core subnational
  regions" line (also the fallback for the map data's
  `mentioned_adm1_regions`) resolves short phrases with the focal country
  as a hint, and with that hint the ADM1 resolver reads a country's own
  name or adjective as its namesake region: a bare "Mexico" listed the
  State of México, and "Australian" in a study of Australian lithium the
  Australian Capital Territory. The scan now skips a phrase that is exactly
  a name or adjective of the region's own country, as the focal-region
  resolver already did; "State of Mexico" is still read as the region,
  and a US state named like a country (Georgia) still reaches the state.
  Across 55 saved analyses, 9 change, each by losing such a region: the
  State of México in 8, among them the committed 2026-06-16 avocado run,
  and the Australian Capital Territory in 1; an analysis that names
  Temascaltepec in the State of Mexico keeps it. Four new tests.
- **The automatic map follows the analysis's focal country and partners.**
  The map-data extraction call names the primary sending country as the
  focal country, so a study whose focal country receives the flows was
  mapped around the sender: "Impact of haze pollution on public health and
  sustainability in Singapore" drew a map of Indonesia, and an Italian
  study of irregular migration one of Libya. The map's focal country is now
  the one the coupling database validation reads, the extracted one joining
  the partners. The own country of every other system except spillover
  systems joins the partners too, so partners the call left out are drawn
  with their flows (Norway, Belgium and Denmark in a study of the United
  Kingdom's electricity interconnectors); a country a system only mentions
  is not added. Replaying the saved map-extraction responses of 19 traced
  runs, 5 change (those three, and two avocado runs gain the Netherlands, a
  system of their analyses) and 14 do not, among them the committed
  2026-06-16 avocado run. Six new tests.
- **The validation block anchors on the focal system's country.** The
  country check took its focal country from the first sending system, and
  from the `[Focal System]` only when the analysis had no sending system,
  and it resolved a name that names two countries to the longer country
  name. The first sending system can be a partner's, and "Mexico — avocado
  exports to the United States" resolves to the United States, so a
  gpt-6-luna analysis of Mexico's avocado trade printed "Focal System:
  United States (USA)" and checked "United States (USA) ↔ Mexico (MEX)".
  The check now takes the country the `[Focal System]` names, in its name
  or else its geographic scope, then the first sending system's, and in a
  name of the form `<country> — <what flows>` the country before the dash.
  Of the 31 gpt-5.5 analyses saved on 2026-10-15, 8 anchored on a partner
  and now anchor on the country their description is about: southern
  Chile's salmon aquaculture had anchored on Peru, Germany's electricity
  imports on France (so the block checked France ↔ Poland, TELECOUPLED,
  where it now checks Germany ↔ Poland, PERICOUPLED), Kenya's exports on
  Tanzania and Rwanda's gorilla tourism on the Democratic Republic of the
  Congo. The validation blocks of the other 23 and of the committed avocado
  run are unchanged. Tests +3 (suite 2,201).
- **Free text reads the adjectives of small states: "Sri Lankan",
  "Bahamian", "Fijian".** `resolve_country_code(..., free_text=True)` and
  `find_country_codes` read a country's adjective only from the alias
  table, and a country's name inside its adjective does not count, since a
  letter follows it. The table lacked "Sri Lankan" and the adjectives of
  most small states, among them the island states the `maritime_adjacency`
  layer gives neighbours at sea. A gpt-6.1-sol analysis of Indian bottom
  trawling in the Palk Bay named Sri Lanka in its systems only as "Sri
  Lankan" ("Northern Sri Lankan coastal fisheries"), so the country
  validation found India alone and left its block out. The table gains 124
  adjectives of 117 units of the country database, and the block reads
  "Sri Lanka (LKA) ↔ India (IND) (at sea)" with `maritime_adjacency=True`
  (telecoupled without it). Left out: adjectives that several units share or that also
  name a wider region (Congolese, Guinean, Micronesian, Macedonian,
  Papuan), two that are region names of the ADM1 database (Kazakh in
  Azerbaijan, Somali in Ethiopia), names of peoples who live in large
  numbers across a border (Tajik, Uzbek, Turkmen, Swazi, Basotho,
  Batswana), and Georgian, which is also the US state's. Fourteen names of
  other places, plurals included, keep the new adjectives from naming a
  country inside the name of a region, steppe, sea or insect: "Inner
  Mongolian", "East" and "West Azerbaijani", "West Timorese", the
  Mongolian Plateau and steppe, the Libyan Sea, the Mongolian locust, and
  the Senegalese grasshopper and locust; "Kosovo Albanian" and "Kosovar
  Albanian" read as Kosovo. For a text that names two countries,
  `resolve_country_code` still gives the country of the longer name, which
  can now be an adjective: "Indian trawlers in Sri Lankan waters" gives Sri
  Lanka (`find_country_codes` gives both). Of 44 saved analyses
  (the 31 gpt-5.5 analyses saved on 2026-10-15 and 13 traced runs), only
  the Palk Bay analysis's validation changes, with `maritime_adjacency` on
  or off. Of the 362 sentences of the RAG corpus and those analyses that
  hold a new word, 139 now name the adjective's country where they named
  none, and 39 that name two countries now resolve to the adjective's.
  The ADM1 alias tables rebuild byte for byte. Tests +48 (suite 2,249).
- **The validation block says when it finds no country besides the focal
  one.** The country check left its block out when the systems named no
  country besides the focal one, so a partner named in words the resolver
  does not read disappeared without a trace: before the adjectives above,
  the Palk Bay analysis printed no block at all. An analysis with adjacent
  or distant systems (an entry of its pericoupling or telecoupling section
  other than a focal system) now gets the block with its focal system and
  a note: "No country other than India (IND) was found in the systems, so
  no country pair was checked against the coupling database." For an
  analysis without such systems the country check still prints nothing.
  Like the other notes of a check that looked up no pair, the report
  prints this one only when it lists no pair. Of the 44 saved analyses,
  the note appears for the Palk Bay analysis alone on the code before the
  adjectives above, and for none with them. Tests +7 (suite 2,256).
- **The country validation note compares the database's verdicts with the
  coupling sections the analysis holds.** The note asked for a revision
  only when the database found a pericoupled pair and the classification
  text never contained "pericoupl", or found only telecoupled pairs and it
  never contained "telecoupl", so a classification that named a coupling
  type only to deny it passed as consistent. A gpt-6.1-sol analysis of
  Indian bottom trawling in the Palk Bay calls the interaction
  "pericoupling—not telecoupling" and has no telecoupling section; with
  `maritime_adjacency` off (the default) its block lists "Sri Lanka (LKA)
  ↔ India (IND)" as telecoupled, and the note said "LLM classification is
  consistent with the coupling database." The analysis now claims the
  coupling types whose sections it holds, since the prompt has the model
  leave out the section of a type it finds absent, so this note asks for a
  revision. The note texts are unchanged, and the subnational (ADM1) check
  still reads the classification text. The 44 saved analyses were replayed
  under the default settings and, for the 12 runs that record their
  settings, under those (`coupling_standard="moderate"`), each with
  `maritime_adjacency` off and on: all 112 notes called the classification
  consistent, and 8 now ask for a revision, those of the analyses of the
  Palk Bay, cruise tourism from the United States in the Bahamas,
  migration from Libya to Italy and the North Sea Link with the toggle
  off. Each of the four denies telecoupling, holds no telecoupling section
  and has one partner country, which the database finds telecoupled
  without maritime adjacency and adjacent at sea with it. Tests +4
  (suite 2,260).
- **The subnational (ADM1) validation note reads the coupling sections
  the analysis holds too.** Like the country note above, it asked for a
  revision only when the classification text never contained "pericoupl"
  or "telecoupl", so a classification that named a coupling type only to
  deny it passed as consistent, and the two notes of one report could
  disagree. For acid rain from Ohio on Ontario under
  `coupling_standard="moderate"`, which makes the two telecoupled, an
  analysis that calls the study "pericoupling, not telecoupling" and holds
  only a pericoupling section got "Consider revising" from the country
  note and "consistent" from the ADM1 note; both now ask for a revision.
  The check compares the focal region with the other regions it finds in
  the analysis, including one the analysis keeps inside its own focal
  system, so an analysis whose focal system spans two adjacent regions
  gets the note unless it has a pericoupling section, whatever its
  classification says (before, only when the classification never named
  pericoupling). None of the 112 replays of the 44 saved analyses
  changes. Eight print an ADM1 block: the two analyses of avocado
  expansion in Michoacán and its effects on neighbouring Jalisco, which
  hold a pericoupling section, and the two of Indonesia's coal exports
  from East Kalimantan, in which the check finds no region besides the
  focal one, each with `maritime_adjacency` off and on. Tests +4
  (suite 2,264).

## [0.2.2] — 2026-10-24

A maintenance release: the Claude adapter works with anthropic 2.x, two
copies of the package no longer clash over the paper cache, place names are
read as texts write them, analyses are parsed in more of the forms models
write, and the adjacency settings reach the prompt and the maps. No
documented API is removed or renamed; `AnthropicAdapter`'s default model is
now `claude-sonnet-5-5`.

Highlights:

- **The Claude adapter works with anthropic 2.x**: anthropic 2.0.0
  (2026-10-21) targets API version 2026-10-21, which has no `temperature`,
  so on a fresh install every `AnthropicAdapter` call raised `TypeError`
  except with `claude-opus-4-7` (0.2.1 too). The adapter now sends
  `temperature` only to SDKs and models that take it (not anthropic 2.x,
  not Claude 4.7 and later), and its default model is `claude-sonnet-5-5`;
  the old default reached its end-of-life on 2026-06-15. New tests run the
  adapter and Claude web search through the installed SDK.
- **The paper cache is safe across installs**: two copies of the package
  on one machine (a checkout and a venv, say) re-extracted the bundled
  papers over each other, so a copy reading them could see part of the
  corpus and fall back to TF-IDF. Each corpus now has its own folder, named
  after the zip's contents and filled before it is put in place.
- **Framework examples checked against the corpus**: the five bundled
  examples were replaced; each now summarises one paper in the literature
  corpus, is laid out coupling-first and gives each system's role per flow.
  The constants of the four retired cases (`SOYBEAN_TRADE`, `PANDA_SDGS`,
  `RIFA_INVASION`, `BEIJING_WATER`) are gone from
  `metacouplingllm.knowledge.examples`.
- **Country and region names read as texts write them**: region names with
  their type ("Narok County"), with a country's name inside ("New South
  Wales") or with other separators, letters or apostrophes resolve; free
  text no longer finds Wales in "New South Wales" or Andorra in "and"; the
  ADM1 alias table grows from 1,145 to 1,256 entries (863 → 922 regions,
  136 → 140 countries); `find_country_codes` is exported from the package.
- **The adjacency settings reach the prompt and the maps**:
  `de_facto_borders` and `coupling_standard` now also apply to the
  pericoupling hint in the system prompt and to the maps, and the
  `metacouplingllm.visualization` map functions take every keyword of the
  functions they wrap.
- **Parsing**: a §6 Research Gaps written as a numbered list or as
  paragraphs, a system scope after a dash and a colon inside a bold label
  are parsed, and a flow whose heading names two categories gets the same
  category in every run.
- **Validation and hints**: a validation note calls the classification
  consistent only when its check classified a pair; the prompt's ADM1 hint
  names a region the description writes; the automatic map's text fallback
  follows the query's framing.

### Changed

- **The five bundled framework examples were replaced.** Each now summarises
  one paper in the literature corpus and was checked against it: Wolong Nature
  Reserve (Liu 2017), South American food trade (Herzberger et al. 2019),
  global marine fishing (Carlson et al. 2020), groundwater bottling and Michigan
  trout streams (Carlson, Taylor and Hughes 2020) and transatlantic wood pellets
  (Parish et al. 2018). The old set misstated some sources, for example the
  fire-ant case cited Liu et al. (2013) for a USA-to-China invasion the paper
  does not describe. Examples are now laid out coupling-first like the analysis
  they model, give each system's role per flow, and use the template's
  cross-coupling vocabulary; tests check that every source paper is in the
  bundled corpus and that country pericouplings match the adjacency data.
- **`AnthropicAdapter`'s default model is `claude-sonnet-5-5`.** The old
  default, `claude-sonnet-4-20250514`, reached its end-of-life on
  2026-06-15 according to the anthropic SDK's deprecation table, so an
  adapter built without `model=` called a retired model. The MANUAL and
  INTRODUCTION examples name the new default.

### Fixed

- **Region names written with their type resolve: "Narok County",
  "Kagoshima Prefecture", "Rangpur Division".** `resolve_adm1_code` returned
  `None` for many names as researchers write them, so adjacency validation
  never engaged for those regions: with the country hint, "Narok County" gave
  `None` while "Narok" gave `KEN033`, and "Rajshahi Division" resolved only
  because the alias table happened to list it, while "Rangpur Division" did
  not. When no strategy matches, the resolver now removes one trailing
  designator and resolves the rest. Region, province, state and oblast count
  in any country, as they already did after a canonical name; county,
  prefecture, division, department, district, governorate and voivodeship
  count only in the countries whose World Bank first-level units carry them,
  so "Washington County" does not become the State of Washington, nor
  "Khulna District" the Khulna Division. The result is refused when the rest
  also names another unit of the same country ("Almaty Province": "Almaty"
  is Almaty City) or matches several regions ("La Paz Department" without a
  country). A name that resolved before is unchanged: of the 183,917
  queries recorded before the change (each World Bank name and alias with
  and without its country hint, alone and followed by a designator, and the
  recorded name-matching queries), none of the 43,883 that resolved gives a
  different code. The alias table gains 18 curated entries, each checked
  against the source its basis cites (1,145 → 1,163 entries, 863 → 872
  regions):
  "Mexico City", "Silesian Voivodeship", "North-West District" (Ngamiland),
  "Barisal", the English names of five more Polish voivodeships and two
  Chilean regions, the full official names of three Chilean regions that the
  World Bank names shorten ("Libertador General Bernardo O'Higgins" for
  "Libertador Gral. Bernardo O'Higgins"), and four spellings the World Bank
  names get wrong ("Lubelskie" for "Lubeiskie", "Małopolskie" for
  "Malopolske", "Arica y Parinacota" for "Arica y Painacota",
  "Zachodniopomorskie" for "Zachodnio-Pomorskie").
  `scripts/validate_adm1_aliases.py` holds the curated list and still
  reproduces the other 1,145 entries byte for byte. Tests +108 (suite
  1,623).
- **Region names that contain a country's name resolve without a country
  hint: "New South Wales", "British Columbia", "Mexico City".** Without a
  hint, `resolve_adm1_code` returned `None` for every name in which
  `resolve_country_code` found a country, so 52 of the 3,374 regions did not
  resolve under their own World Bank names, some read as another country:
  "New South Wales" and "East New Britain" as the United Kingdom, "Northern
  Ireland" as Ireland, "Port Of Spain" as Spain, "New Jersey" as Jersey,
  "Thai Binh" as Thailand. It now refuses only a name that is a country's ISO
  code, name or alias (what `resolve_country_code` tests with the new
  `substring=False`), alone or among the connector and administrative words
  its matcher ignores ("of Mexico", "State of Mexico", "Niger State");
  without that last part, n-grams of running text such as "region of
  Mexico" (from "the Michoacán region of Mexico") would resolve to the State
  of México. The 33 names with another word besides a country's name
  resolve to their own regions, as do the curated aliases "Mexico City",
  "Lesser Poland", "Greater Poland" and "Magallanes and the Chilean
  Antarctica"; the 19 that are a country's name ("Georgia", "Niger",
  "Wales", "Est", which is Estonia's ISO code) still need the hint, and so
  now do "México" and "Panamá" (next entry). A research description naming
  such a region ("Wool exports from New South Wales") now counts as
  subnational for the validator and the map. Of the 14,421 recorded
  name-matching queries, eight give a different result, each listed with
  its reason in the regression test: "British Columbia", "Western
  Australia", "Ile-de-France", "Île-de-France", "Ciudad de Mexico" and
  "Mexico City" resolve without a hint, and "México" and "Estado de México"
  no longer do. Of the 124,013 phrases with a
  country's name in them among the one- to four-word phrases and capitalised
  word groups of the 421 corpus papers and the avocado run, 23 resolve
  differently without a hint: 22 to the region they name (New Jersey,
  Western Australia, New South Wales and others) and "México" to `None`.
- **The alias table takes English names that contain a country's name:
  "Upper Austria", "Inner Mongolia", "North Holland", "East Azerbaijan"
  (1,163 → 1,201 entries, 872 → 897 regions, 136 → 138 countries).**
  Validation rule G of `scripts/validate_adm1_aliases.py` dropped every
  generated alias in which `resolve_country_code` found a country, 64 of
  them, because the resolver read such names as the country without a hint
  (entry above). It now drops only a key that is a country's code, name or
  alias, 4 of them ("hong kong", "kuwait", "french guiana", "saint
  martin"). Of the 50 aliases this admitted, each checked against
  Wikipedia's lists of the countries' divisions and the units' own
  articles, 38 ship and 12 went on the review denylist: the capital-city
  namesakes "kuwait city", "luxembourg city" and "panama city"; "french
  riviera", the coast of Provence-Alpes-Côte d'Azur; generic labels that
  span several units, "northern", "eastern" and "western kazakhstan",
  "north lebanon" (also Akkar), "south lebanon" (also Nabatieh) and
  "southwest ethiopia" (the RAG corpus's "southwestern Ethiopia" studies lie
  in Jimma Zone, Oromia); the former name "lower congo" (Bas-Congo, renamed
  Kongo Central in 2015); and the calque "isle of france", once the name of
  colonial Mauritius. Seven others are now redundant (rule R1): with the
  country hint they resolve without an alias ("british columbia", "port of
  spain"). Deduplication (rule D0) now keeps the curated record when a
  generated alias has the same key and code, so "mexico city", "lesser
  poland" and "greater poland", which the generation run had also
  proposed, keep their cited sources in the audit table. The 14,421
  recorded name-matching results are unchanged.
- **`resolve_country_code` ignores accents and reads the World Bank's
  country names.** "México", "Perú", "Panamá", "Curaçao" and "Réunion"
  returned `None`, as did "España", "Brasil", "Bangladeshi", "Kyrgyz
  Republic", "Slovak Republic" and "Lao People's Democratic Republic", and
  the World Bank's "Congo, Dem. Rep." and "Korea, Dem. People's Rep." gave
  the Republic of the Congo and South Korea. Case, accents, curly
  apostrophes and repeated spaces are now ignored, and a leading "the" when
  the text is a whole name ("the Gambia"). New aliases add the two names in
  the country's own language, "Bangladeshi", and the World Bank's names that
  resolved to `None` or to another country. In its country list
  (api.worldbank.org, read 2026-10-16) 12 of the 217 economies did, and 11
  now resolve, among them "St. Lucia", "Virgin Islands (U.S.)" (read as the
  United States), "St. Martin (French part)" (as France) and "Puerto Rico
  (US)" (next entry); the Channel Islands have no ISO code. In the
  boundary data behind the ADM1 database, "Democratic Republic of Congo" and
  "D. P. R. of Korea" gave COG and KOR, so for their regions web search
  wrote the Republic of the Congo and South Korea into its queries. Tests
  +78 with the two entries above (suite 1,701).
- **"Puerto Rico" resolves to Puerto Rico, not the United States.** The
  alias table listed "puerto rico" twice, as PRI and further down as USA,
  and the later key wins, so `resolve_country_code` read Puerto Rico as the
  United States, although the country pericoupling table, the ADM1 database
  and the World Bank boundaries of both maps give it its own code, PRI. A
  map with Puerto Rico as its focal country showed the United States, with
  Canada and Mexico pericoupled, and arrows from Puerto Rico started in the
  middle of the contiguous United States; `lookup_pericoupling` called
  Puerto Rico and Mexico pericoupled, and the database hint for a research
  description naming only Puerto Rico gave the United States as its focal
  country, with Canada and Mexico as neighbours. With the country hint
  "Puerto Rico", `resolve_adm1_code` found none of the island's eight regions
  ("San Juan" gave `None`, "Montana" the US state), nor did the map's
  region scan of an analysis about Puerto Rico, and web search named their
  country the United States ("Ponce, United States"). "Puerto Rico", the
  World Bank's "Puerto Rico (US)" and its boundary data's "Puerto Rico
  (U.S.)" now resolve to PRI, which the pericoupling table gives no
  pericoupled neighbour. A new test fails on a repeated alias key; the two
  other repeats in the table gave the same code twice.
- **ISO 3166 names written inverted resolve to their own country.** In
  Debian's iso-codes data (the names pycountry gives) and Wikipedia's table
  of ISO 3166-1, "Korea, Democratic People's Republic of" gave South Korea,
  "Congo, The Democratic Republic of the" and "Congo, Democratic Republic
  of the" the Republic of the Congo, "Virgin Islands, British" and "Virgin
  Islands (British)" the United Kingdom, and "Virgin Islands, U.S." and the
  official name "Virgin Islands of the United States" the United States,
  each through a shorter name inside it. Seven aliases add them. Of the 433
  names of the 249 entries in iso-codes (short, official and common), all
  now give their own code except "Pitcairn" and the official names of
  Gabon, Greece, Rwanda and Togo ("Gabonese Republic"), which give `None`,
  and the names of three places the package has no code for: Antarctica
  gives `None`, British Indian Ocean Territory the United Kingdom and South
  Georgia and the South Sandwich Islands Georgia. Tests +10 with the
  previous entry (suite 1,711).
- **A word that only begins a region's name no longer resolves to that
  region: "other" is not Other Territories, nor "Puerto" Puerto Plata.**
  Without a country hint, `resolve_adm1_code` took a single word that began
  a longer World Bank name, or that a slash or an accented letter set off
  inside one, for that region. The prompt's ADM1 hint, web search and the
  map's region scans try each word of a description on its own, so "How
  does soybean trade between Brazil and China affect other countries?" got
  Other Territories (Australia) as its focal region, "the European Union"
  La Unión (El Salvador), "Federal subsidies" Distrito Federal (Brazil),
  "the lower Mekong" Lower River (The Gambia), "Coffee exports from Puerto
  Rico" Puerto Plata (Dominican Republic) and "San Juan, Puerto Rico" San
  Juan/Laventille (Trinidad and Tobago), and web search wrote these regions
  into its queries. Of the 51,848 distinct words, as written, of the 421
  corpus papers, 648 resolved without a hint and 177 of them no longer do:
  "other", "area", "under", "long", "cross", "sector", "River", parts of
  longer names ("Minas", "Addis") and given names and surnames ("María",
  "Khan", "John"). A single word now resolves without a hint only as a
  whole name, name variant or alias; with a hint it may still begin a
  longer name ("Badakhshan" with "TJK"). The short names that are a
  region's own resolve through 48 new aliases ("Beijing", "Shanghai",
  "Xinjiang", "Michoacan", "Veracruz", "Madrid", "Tbilisi"): rule R1 of the
  alias build no longer drops as redundant a one-word key that the resolver
  found only as the start of a longer name, which admitted 50 generated
  aliases, and the common English words "northwest", "oriental" and "udon"
  went on the review denylist; "Brussels" is curated. Names written with
  spaces for their hyphens now match ("Schleswig Holstein", "Baden
  Württemberg"), which text scans need, as they split words at hyphens;
  seven aliases this makes redundant are gone ("dar es salaam"). The table
  goes from 1,201 to 1,242 entries (897 → 920 regions, 138 → 140
  countries), and rule C1 caps only a region's generated aliases at three,
  so Magallanes keeps its two curated ones. Of the 14,421 recorded
  name-matching queries, ten change, each listed in the regression test:
  eight words no longer resolve ("other", "Union", "federal") and "Ile de
  France" and "KwaZulu Natal" now do. Tests +30 (suite 1,741).
- **Region names written with other separators, letters or apostrophes
  resolve: "Trans-Nzoia", "Skåne", "Murang’a".** `resolve_adm1_code` returned
  `None`, even with the country hint, for names that differ from a World Bank
  name or alias only in how their words are joined or spelled: a hyphen, en
  dash or nothing where the World Bank writes something else ("Trans-Nzoia"
  for "Trans Nzoia", "Taita–Taveta", "Bío Bío" for "Biobio", Botswana's
  "North-East District" for "North East"), a curly, other or no apostrophe
  ("Murang’a" for "Murang'a", "Valle d’Aosta", "Hawkes Bay" for "Hawke's
  Bay"), and the å, ä, ö, ø and ü that the World Bank spells out in Swedish,
  Norwegian and some German names ("Skåne" for "Skaane Laen", "Thüringen" for
  "Thueringen"). With the hint, the World Bank's multi-word names returned
  `None` when written with hyphens in 769 of 1,038 cases, with en dashes in
  1,209 of 1,211 and with no separator in 1,205 of 1,211, and its 57 names
  with an apostrophe or grave accent in 266 of 280 variants written with ’, ‘,
  ʼ, `` ` `` or none; all now resolve, except names that two units of a
  country share. When neither the strategies nor the designator retry resolve
  a name, the resolver compares it with every name and alias by a spelling key
  that drops spaces, hyphens, dashes and apostrophes and takes those letters
  both as written and spelled out; failing that, it repeats the designator
  retry with the rest compared the same way ("Trans-Nzoia County"). A key must
  identify one region, in the hinted country when a hint is given, so "Nord
  Ouest" without a hint (Haiti's Nord-Ouest and Cameroon's "Nord - Ouest")
  stays `None`, and without a hint a name that is a country's is refused as by
  the strategies. On the 200 research descriptions of the MetacouplingChat
  set, the prompt builder now finds the labelled focal region of "The cherry
  boom in O'Higgins, Chile", where it found none; the other 199, the
  subnational-scope check on all 200 and the validator's ADM1 and flow-map
  results on 63 saved analyses are unchanged. A name that resolved before is
  unchanged: of the 1,440,634 queries recorded on main before the change (each
  World Bank name, name-index key, alias key and alias display with and
  without its country hint, alone and followed by each designator; the
  recorded name-matching queries; and 1,177,308 separator, spelled-letter and
  apostrophe variants of the same names), none of the 213,720 that resolved
  gives a different code. Of the 359,366 that now resolve, 359,356 are
  variants resolving to the region they were made from, and the other 10, dash
  and joined forms of "North West District", are Botswana's North-West
  District. The alias table gains 14 curated entries, each checked against the
  source its basis cites (now 1,256 entries for 922 regions): the Swedish
  counties Halland, Kronoberg, Jönköping, Gävleborg, Örebro and Skåne by name
  alone (the World Bank names keep the Swedish genitive, "Hallands Laen", and
  spell out the letters, so the unaccented "Orebro" missed "Oerebro Laen";
  Stockholm is left out because in research text it mostly means the Stockholm
  Resilience Centre or Convention), the Danish names of the five Danish
  regions ("Region Midtjylland"), "Fryslân", "Hamadan" and "Khanty-Mansi
  Autonomous Okrug". Tests +126 (suite 2,017).
- **Free text names a country only where it names the country: "New South
  Wales" is not Wales, "South America" not the United States, "and" not
  Andorra.** `resolve_country_code` returns the country of the longest name
  or alias it finds in a text, so the callers that read countries out of
  free text read a place named after a country as that country, and a word
  that is a country code as that country. On the 421 papers of the RAG
  corpus, read as each caller other than web search splits text, 162 to 182
  papers per caller had the first kind of misread:
  - continents: "South America" and "Latin American" as the United States;
  - regions of other countries: "Inner Mongolia" as Mongolia in 30 papers,
    "British Columbia", "New Mexico", "New England";
  - seas and basins: "Indian Ocean", "Gulf of Mexico", "Congo Basin".

  As web-search queries, 129 of the 421 paper titles took Andorra as their
  national focus through the word "and", and 14 searched for a wrong
  country's exports ("Andorra ... export destinations"). The pronoun "us"
  read as the United States in 83 to 89 papers for each caller that reads
  lower-case words.

  The new `free_text=True` skips a country's name or alias found only inside
  the name of another place. The other places are the ADM1 database's
  region names and aliases that hold another country's name, and a list of
  continents, seas, lakes, rivers, basins and regions. A code, and the alias
  "us", count only when written in capitals. These callers now read with it:
  - the map's market and partner chunks, the focal-country pick, the system
    roles, and the country after a comma in a region's name ("Sydney, New
    South Wales") in `core`;
  - both world map extractors.

  The country mentions of an analysis, the prompt's country hint and web
  search's national focus read with `find_country_codes`, which applies the
  same rules (see its entry below).

  New aliases cover names a shorter alias read as another country: "North
  Korean" and "DPR Korea" (South Korea), "South Sudanese" (Sudan) and
  "Guinea Bissau" (Guinea). "Lao" is added too: free text now reads the code
  LAO only in capitals. With it, Vietnam's "Lao Cai" holds a country's name,
  like "Thai Binh"; it still resolves to its own region with or without a
  hint.

  On the same papers, no chunk caller loses a correct reading, and the
  country mentions' wrong countries summed over papers fall from 266 to 12.
  In the committed avocado run, "Central American receiving markets" no
  longer reads as the United States, and no output changes. Of the 14 title
  queries, none now names a wrong country. Still read as countries:
  - homonyms (Chad Wong, Panama disease, "Indian" for Indigenous peoples);
  - acronyms written as codes (LCA).

  The alias build still reproduces both alias tables byte for byte. Tests
  +73 (suite 1,814).
- **A §6 Research Gaps written as a numbered list is parsed.**
  `parse_analysis` read §6 with the bullet extractor, which takes only dash,
  asterisk and `•` items, so a §6 written as `1. **Label**: ...` gave an empty
  `research_gaps`: the full report and the Markdown and Word exports left §6
  out, the summary, comparison and component views reported no gaps, and the
  countries and terms it named were missing from every scan of the analysis
  text (the maps' text-scan fallback, ADM1 resolution, `recommend_papers()`).
  §6 now also takes numbered items (`1.` or `1)`); the other sections still
  take bullets only, since a numbered line there can be a heading such as
  `1. **Matter Flow**`. Of 31 gpt-5.5 analyses saved on 2026-10-15, 7 wrote §6
  as a numbered list; each now yields its 6 to 8 gaps, and the other 24 parse
  exactly as before. Tests +4 (suite 1,454; the 1,441 in REPRODUCING predated
  the nine tests #167 added).
- **A system whose scope follows a dash is parsed.** `parse_analysis` read a
  system's scope only in parentheses, as the output template writes it
  (`**Receiving System (distant)**: Nigeria`), so a heading such as
  `**Receiving System — distant**: Nigeria` was not read as one: the system was
  lost, its lines dropped or, after another system's heading in the same block,
  merged into that system, overwriting its fields. The full report and the
  Markdown and Word exports left it out, the maps' sending, receiving and
  adjacent country lists and the country-level pericoupling check against the
  coupling database missed its countries, and its text was missing from the
  scans of the parsed analysis (ADM1 resolution, `recommend_papers()`). System
  headings, and the flat-bullet fallback, now also take a scope after an em
  dash, en dash or hyphen when it starts with `adjacent` or `distant`, and read
  it as a scope in parentheses is read. Of 31 gpt-5.5 analyses saved on
  2026-10-15, 4 wrote 18 such headings, each ahead of any other system heading
  in its block; each of the 4 now gains its 3 to 6 systems, and everything else
  in the 31 parses exactly as before. Tests +9 (suite 1,463).
- **A §6 Research Gaps written as paragraphs is parsed.** `parse_analysis`
  took only §6's list items (dash, asterisk, `•` or numbered), so a §6 written
  as plain paragraphs or as `**1. Label**` lines gave an empty
  `research_gaps`: the full report and the Markdown and Word exports left §6
  out without notice, and the scans of the analysis text (the maps' text-scan
  fallback, ADM1 resolution, `recommend_papers()`) missed it. A §6 without
  list items is now read as paragraphs: each paragraph is a gap, a paragraph
  that is only a bold label or a heading opens the paragraph after it, a
  number at the start of a bold label is dropped as a list marker is, and
  rules (`---`, `═══`) are skipped. A §6 with list items still yields only
  them, except that a spaced rule such as `- - -`, which read as a dash item,
  no longer does. None of the 31 gpt-5.5 analyses saved on 2026-10-15 writes
  §6 without list items, and all 31 yield the same gaps as before.
- **A system scope that says more than "adjacent" or "distant" is read as
  that word.** `parse_analysis` stored a qualifier such as `(adjacent
  interaction)` whole as the system's `system_scope`, which `core.py` and the
  maps compare with "adjacent", so a system headed `**Sending System (adjacent
  interaction)**: Mexico` was not treated as adjacent: the maps put Mexico in
  the sending role, and a flow from "neighboring producers" got no map arrow.
  The scope is now the qualifier's leading "adjacent" or "distant", and a
  qualifier that says more is kept whole as `system_scope_qualifier`, which
  the report's system label shows as before (`Sending System (adjacent
  interaction)`); a qualifier that starts with neither word ("regional", "not
  adjacent") is the scope as written. Of the 31 saved analyses, 4 head 8
  systems with such a qualifier, 7 distant (`distant coal importer`) and 1
  adjacent (`adjacent interaction`); their scopes now read "distant" or
  "adjacent", and their reports, exports, map roles, map arrows, coupling
  checks and paper-search terms are unchanged (old/D12_r0's Mexico, the
  adjacent case, was already adjacent on its maps through another system).
- **A label with its colon inside the bold is parsed.** `**Focal System:**
  Michigan` gave the system name `** Michigan`, and `- **Human subsystem:**
  Farmers` under it the value `** Farmers`. A flow heading such as `**Matter
  Flow:**` was not read as one, so its flow lost its category and split in
  two, and `- **Direction:** Brazil → China` gave the direction `** Brazil →
  China`. An agent written `[Individuals / households] **Farmers:** ...` got
  the name `**Farmers` and a description starting with `**`, and a cause or
  effect heading `**Economic:**` opened a category `economic:` apart from
  `economic`. System headings and the lines under them, the flat-bullet
  systems fallback, flow headings and their `Direction` and `Description`
  lines, the one-line flow bullets (`[Matter] **Brazil → China:** ...`,
  `**Category:** Matter | **Direction:** ...`), agents, and cause and effect
  headings now read the same with the colon inside the bold as after it.
  Free text keeps its colons as written, such as an effect item `**Mexico:**
  ...`. None of the 31 saved analyses writes a colon inside the bold. Tests
  +52 with the two entries above (suite 2,069).
- **The adjacency settings reach the prompt hint and the maps.**
  `MetacouplingAssistant` passed `de_facto_borders` and `coupling_standard`
  only to the post-LLM validation; the pericoupling-database hint in the
  system prompt and the automatic map called the adjacency lookups with the
  defaults, so with other settings the hint could contradict the validation.
  With `coupling_standard="lenient"`, a description of acid rain from Ohio
  falling on Ontario got a hint listing only Ohio's five US neighbours, while
  the validation counted Ontario, across Lake Erie, as a cross-border
  neighbour. `PromptBuilder`, `plot_focal_country_map`, `plot_analysis_map`
  and `plot_focal_adm1_map` (and their `metacouplingllm.visualization`
  wrappers) now take both settings as keyword arguments, and the assistant
  passes its own to the hint, the map and the map's same-country flow arrows.
  The defaults are the lookups' own: with them, the system prompt for each of
  212 research descriptions (built directly and by a default assistant) and
  the map classifications for every country (249, both country maps) and
  every ADM1 region (3,374) are byte-identical to before. Tests +43 (suite
  1,506).
- **The `metacouplingllm.visualization` map functions take every keyword of
  the functions they wrap.** These wrappers of `visualization.worldmap` and
  `visualization.adm1_map` listed only some of their keywords and raised
  `TypeError` on the rest: `adm0_shapefile` and `mentioned_countries` for
  `plot_focal_country_map`; `adm0_shapefile`, `extra_mentioned_countries`,
  `mentioned_countries_override`, `focal_code_override` and `flows` for
  `plot_analysis_map`; `mentioned_countries`, `mentioned_adm1_codes` and
  `flows` for `plot_focal_adm1_map`. The top-level `metacouplingllm.plot_*`
  functions pass `**kwargs` through and were not affected, nor were MANUAL's
  examples, which import those or the implementations. The wrappers now have
  the signatures of the functions they wrap; tests compare the two and check
  that every keyword reaches the implementation unchanged through both
  wrappers. Tests +9 (suite 1,515).
- **The pericoupling hint finds every country a research description names, in
  the order it names them.** When no ADM1 region is found, the system prompt's
  pericoupling lookup pairs the first country the description names (the focal
  country) with each other one, or lists its neighbours when it is the only one
  (`PromptBuilder._build_coupling_hint`). It read the description in
  consecutive chunks of up to four words, one country per chunk, so a name
  across two chunks was missed ("Coffee production in Costa Rica" gave no
  hint), a second name in a chunk was dropped ("Mexico and Canada avocado
  trade" gave Canada alone, as the focal country), names with a hyphen,
  apostrophe or diacritic did not match (Guinea-Bissau gave Guinea), and a word
  alone in its chunk could be read as an ISO code ("between 2000 and 2024" gave
  Andorra). The scan now takes, at each word, the longest run of words that is
  exactly a country's name or alias, then goes on after it: names are read
  whole, without the shorter names inside them ("Papua New Guinea" gives no
  Guinea), names such as "Côte d’Ivoire", Türkiye and "U.S." match, and
  countries keep the order of first mention. "US" counts only in capitals, and
  a three-letter code only in capitals and set apart by punctuation, as in
  "(BRA)", so the pronoun "us", acronyms such as LCA and words such as "and"
  are not read as countries. The scan is `find_country_codes` (next entry),
  which also reads the names of other places, such as "South America", as no
  country. On 200 research descriptions written for testing, 55 countries the
  descriptions name are added and 31 misreads dropped: 13 words read as
  codes, mostly "and", 14 regions of other countries such as British Columbia
  and New Jersey. The first country found is the labelled focal country in
  107 of the 196 labelled descriptions, against 101. On the 9,713
  non-overlapping chunks of up to 250 words that the retrieval chunker cuts
  from the 421 bundled papers:
  - 495 countries the chunks name are added;
  - 2,855 misreads are dropped: words read as codes 2,209 (mostly "and"),
    continents 301, the pronoun "us" 164, regions of other countries 105,
    seas and basins 45, and 31 cut names, homonyms and names without an
    alias of their own;
  - so are three acronyms LCA (Saint Lucia's code), and one Puerto Rico,
    which the old alias read as the United States;
  - three added readings are a given name: "Germán" read as German.

  Tests +29 (suite 1,843).
- **`find_country_codes` reads every country a text names; web search's
  national focus and an analysis's country mentions use it too.** The scan of
  the entry above moved to `knowledge/countries.py` as
  `find_country_codes(text, *, capitals=False)`, exported from the package.
  It applies the free-text rules of `resolve_country_code`:
  - the name of another place uses up its words and names only the place's
    own country: "South America", "the Gulf of Mexico", "New South Wales",
    "the Congo basin" and the pau-brasil tree name none, "Inner Mongolia,
    China" names China;
  - names are compared as `resolve_country_code` compares them, so accents
    fold ("México", "Perú");
  - up to three punctuation marks may complete a name ("U.S.", "Virgin
    Islands (U.S.)").

  Scanned alone, each country name, alias and place name gives what
  `resolve_country_code(..., free_text=True)` gives.

  Web search's national focus is now the first country a query names. It
  was read from four-word phrases of the query, then shorter ones down to
  single words, which took:
  - the longest name in the first phrase holding one ("Mexico and Canada
    avocado trade" focused on Canada);
  - pieces of other places' names ("Soybean exports from South America" on
    the United States, "Salmon bound for British Columbia ports" on the
    United Kingdom).

  On the 200 research descriptions the focus is wrong for none, against 12,
  and is the labelled focal country for 107 of 196, against 104. On the 421
  paper titles as queries it is wrong for none, against 8.

  An analysis's country mentions are read with `capitals=True`, a name
  counting only where it starts with a capital letter. They serve the ADM1
  relevance guard, the country set of the region scan and the ADM1 code list
  of the map-extraction prompt. They were capitalised word groups, which a
  lower-case word, a hyphen or an apostrophe ended: "Trinidad and Tobago",
  "Côte d'Ivoire" and "Timor-Leste" named no country, "the Congo basin" named
  the Republic of the Congo and "North-American" the United States. On the
  421 papers, 92 countries the text names are added, and misread countries
  fall from 10 to 6, all homonyms such as "Panama disease". The avocado run's
  mentions are unchanged.

  Tests +35 (suite 1,878).
- **A system's scope that opens with its country's name reads as the
  country, not as the country's namesake region.** To find a focal region in
  an analysis, `_resolve_adm1_from_analysis` reads each system's scope as
  "region, …, country", the last comma part giving the country hint. When
  the first part was the hinted country itself, it resolved to the region of
  that name: "Mexico, especially Michoacán and Jalisco, Mexico" gave the
  State of México (MEX015), and scopes opening with Guatemala, Panama or
  Luxembourg gave their namesake regions. Thirteen countries' names resolve
  to one of their own regions when the country is the hint. The first part
  is no longer read as a region when it is only the hinted country's name.
  "Michoacán, Mexico", "State of Mexico, Mexico", "Panamá Province, Panama"
  and "Georgia, United States" resolve as before; a namesake region written
  by its bare name with its country ("Panamá, Panama") no longer does.

  The committed avocado run's focal scope opens "Mexico, especially the
  Michoacán Avocado Belt" and ends "while Data México reports … US$3.525
  billion". That last part used to read as the United States (from "US$"),
  so the scope gave no region; since `resolve_country_code` ignores accents
  (above), it reads Mexico, which made the scope the State of México. It now
  gives no region, and the run's callers of the country and region resolvers
  return what they did before this release's country changes. Tests +10
  (suite 1,888).
- **The automatic map's text fallback follows the query's framing.** When the
  map-data extraction fails or returns no focal country, `_generate_map`
  reads the map from the analysis text, and its first attempt drew an ADM1
  map whenever it could resolve a region there. A query about a country
  ("Impact of avocado production and trade in Mexico on sustainability")
  whose analysis gives the scope "Michoacán, Mexico" got a map of Michoacán,
  while with map data the same query gets the country map. The attempt now
  drops the region when the query names none, as the map-data path does and
  as MANUAL §10 describes. A query that names a region ("Avocado production
  in Michoacán, Mexico") still gets the ADM1 map, and so does a direct
  `_generate_map` call made without a query. Tests +3 (suite 1,891).
- **A pericoupling validation note no longer calls the classification
  consistent when its check classified no pair.** After each analysis the
  country check and, when the research description names a subnational
  region, the ADM1 check compare the classification (§1) with the pairs
  they look up in the adjacency databases, and each writes a note. A check
  that looked up no pair still noted that the classification was
  consistent with its database. With Thailand as the sending system and
  "Nigeria and China" as the spillover system, the country check skips
  both partners, since spillover partners are not checked, and its note
  read "LLM classification is consistent with the coupling database." An
  analysis of acid rain from Ohio falling on Ontario that names Ontario
  only in a system's name and scope, which the region scan skips, got two
  notes that contradict each other under the default
  `coupling_standard="moderate"`: the country check's "Ohio (USA036) ↔
  Canada (CAN): TELECOUPLED … Consider revising." and the ADM1 check's
  "LLM classification is consistent with the ADM1 pericoupling database.",
  although it had classified no region (under `"lenient"` the two notes
  agreed, and the ADM1 one was just as unchecked). A check that looked up
  no pair now notes that nothing was checked: "No partner country was
  checked against the coupling database (partners in the spillover role
  are not checked)." or "No subnational region other than the focal region
  was checked against the ADM1 pericoupling database." The report
  (`result.formatted`) prints such a note only when it lists no pair, so it
  never joins the line that calls the classification consistent with both
  databases. The note of a check that looked up a pair is unchanged; MANUAL
  §7 and §8 say when each note appears. On the 31 gpt-5.5 analyses saved on
  2026-10-15 and the committed avocado run, each validated under the three
  coupling standards and both `de_facto_borders` settings (192 reports),
  every check that looked up a pair keeps its note and 180 validation
  blocks are byte-identical. The other 12 come from the two analyses of
  Indonesia's coal exports to China and India, whose ADM1 check finds no
  region besides East Kalimantan: their Note now reads "LLM classification
  is consistent with the coupling database." instead of claiming
  consistency with "the coupling databases (country adjacency + ADM1
  adjacency)". Tests +35 (suite 2,104).
- **A flow whose heading names two categories gets the same category in
  every run.** `parse_analysis` reads a flow's category from its heading
  (`**Matter Flow**`), its bracket tag (`[Matter]`), its `category:` field
  or, failing those, the bullet itself. The six category names were kept in
  a set and the first one found in the set's order won, so when the text
  named two, the category depended on the hash seed, which Python draws
  anew for each process unless `PYTHONHASHSEED` is set. In one of the 31
  gpt-5.5 analyses saved on 2026-10-15 (Germany's electricity imports from
  France and Poland and LNG from the USA), the flow headed
  `**Energy and Matter Flow**` was energy under 11 of 16 seeds and matter
  under the other 5. The category labels the flow in the report
  (`[Energy]`), files it under the Markdown and Word exports' per-category
  Flows subsections, colours its arrow on maps drawn from the parsed flows
  and enters the map-extraction prompt. A category's own name now counts
  before a word that only suggests one (goods, money, power …), and among
  several the one the text names first wins: "Energy and Matter Flow" is
  energy, "Matter and Energy Flow" matter. Among the words that only
  suggest a category, the first named also wins where the alias table's
  order decided before ("Labour and money" was capital and is now people).
  On the 31 analyses and the committed avocado run (531 flows, all under
  bold headings), each parsed under 16 seeds, every parse is now the same
  under all 16 and matches the old parse field for field, except that one
  flow under the 5 seeds that read it as matter; none of the 16 distinct
  flow headings names two categories through such words alone. Tests +13
  (suite 2,117).
- **The prompt's ADM1 hint names a region the description writes, not one
  that a common word or another place's name happens to match.**
  `PromptBuilder._build_adm1_pericoupling_hint` took as the focal region the
  first run of up to five words that `resolve_adm1_code` resolved, in any
  case and without a country, and listed that region's neighbours. Common
  words, pieces of country names and the names of lakes, rivers and bays
  matched regions elsewhere: "has" gave Has (Albania), "forest" Forest
  (Guernsey), "New Zealand" Zealand (Denmark), "Guinea-Bissau" the Sector
  Autonomo De Bissau, "Mutsu Bay" Bay (Somalia), "Okavango Delta" Delta
  (Nigeria), "Lake Tanganyika" Tanganyika province (DR Congo), "Mary River
  mine" Mary (Turkmenistan) and "Southeast Alaska" Southeast (North
  Macedonia); Ghana's "Western Region" gave Bahrain's, and a town, "Santa
  Rosa", in a description of Ecuador gave Guatemala's department. As the
  ADM1 hint takes the place of the country hint, such a match also dropped
  the country-pair reference. A run of words now names a region only when it
  is written as a name (capitalised, with lower-case connectors such as "do"
  or "es" inside and a unit word such as "oblast" at the end), is not part of
  a country's name or of a feature's ("Ohio River", "Lake Tanganyika", "Gulf
  of California"), and, for a lone compass or feature word ("Bay", "West",
  "Delta"), when the text names the region's country. A name several regions
  share is read in the countries the text names, then in those of the other
  regions it names ("Central Region" in Ghana, "Punjab" beside Kerala), and
  Vietnamese letters are read ("Bình Phước"). The focal region is the first
  one named whose country the text names, another named region shares, or
  borders one of those, so a region of an unrelated country, usually a
  namesake, is passed over. A country's name that a region elsewhere also
  has is read as the one the rest of the text supports more: "Georgia" is the
  US state in "Georgia, United States" or beside Alabama or Florida (which
  Uruguay also has), and the country beside Tbilisi, Russia or Armenia;
  "Gaza" is Mozambique's province beside Maputo and Palestine beside Egypt. A
  tie keeps the country, and the country hint leaves out a name read as a
  region: until now "Georgia, United States" got the hint for the country
  Georgia. On 200 research descriptions with known focal units, the hint
  names the right region for 116 of the 127 about a province (99 before), a
  wrong one for 9 (26) and none for 2 (2), England and Scotland, which are
  read as the United Kingdom; the 9 are regions the text names before its
  focal one (Bogotá before Cundinamarca). Of the 73 descriptions about a
  country or another place, 33 get a regional hint (47 before), each for a
  region the text names. Tests +25 (suite 2,142).
- **A country's name that a region elsewhere also has is read as the run
  reads it, in the validation, the report and the maps.** The prompt hint
  read "Georgia" as the US state where the description supported it, but
  the rest of a run resolved each system name on its own, so "Georgia" was
  always the country. For a description of broiler chicken production in
  Georgia, United States, with an answer naming Georgia, Alabama, Iowa and
  China, the country check took Georgia (GEO) as the focal country and
  checked Georgia (GEO) ↔ China, the ADM1 check checked nothing, and a map
  drawn from the analysis centred on the Caucasus. Inside a
  `knowledge.countries.read_names_as_regions(readings)` block, each name in
  *readings* now reads as a region elsewhere: `resolve_country_code` and
  `find_country_codes` give the region's country, `resolve_adm1_code` the
  region; outside a block nothing changes. `knowledge.places.place_readings`
  gives those readings for a text by the hint's rule, and `read_places`,
  which moved there from the prompt builder, the countries and regions the
  text names. `MetacouplingAssistant` builds each result inside a block read
  from the research description and the answer and runs web search inside
  one read from the description, and `plot_analysis_map` called on its own
  reads the analysis's text. In the example the country check now takes the
  United States as the focal country, the ADM1 check takes Georgia (USA011),
  with Alabama pericoupled and Iowa telecoupled, and the map's focal country
  is the United States; a description of wine exports from Georgia to Russia
  keeps the country. Built through `analyze()` with a stub client, the
  reports of the 31 gpt-5.5 analyses saved on 2026-10-15 and of the
  committed avocado run are byte-identical to main's: none names such a
  country. Tests +14 (suite 2,156).
- **The Claude adapter works with anthropic 2.x.** anthropic 2.0.0
  (2026-10-21) targets API version 2026-10-21, which removed `temperature`,
  `top_p` and `top_k`: a request that sends one gets a 400 on every model,
  and the SDK's `messages.create` and `messages.stream` no longer take them.
  `AnthropicAdapter` sent `temperature` for every model but
  `claude-opus-4-7`, so with anthropic 2.x every `chat` call raised
  `TypeError`. The adapter now sends `temperature` only when the installed
  SDK's `messages.create` takes it, and never for Claude 4.7 and later
  models, which accept only the default under the older API version as
  well (`claude-opus-4-8` and the Claude 5 models join `claude-opus-4-7`).
  With anthropic 2.x a Claude request samples at the API's defaults
  (temperature 1.0), so `temperature=` has no effect on Claude. The
  web-search backend never sent `temperature` and was not affected. The
  other Anthropic tests use stand-in clients, so none of them noticed; new
  tests drive the adapter and the web-search backend through the installed
  SDK over a mock HTTP transport (no network, no key), and they fail on the
  old adapter with anthropic 2.3.0. Tests +10 (suite 2,166).
- **Two copies of the package no longer clash over the paper cache.**
  Every copy on a machine (a checkout, a worktree, an installed wheel)
  extracts the bundled `Papers.zip` into `<tempdir>/metacoupling_rag_cache`.
  The extraction counted as current only while its stamp matched the zip's
  mtime, and each copy's zip has its own, so a second copy deleted the
  folder and extracted it again in place, under any copy reading it. In a
  fresh venv run beside a test suite, the RAG engine found 324 of the 421
  papers (8,193 chunks), so the precomputed embeddings no longer matched
  and it fell back to TF-IDF. The extraction now goes to a folder named
  after the zip's SHA-256, so copies whose zips have the same contents
  share it and a different zip gets its own; a new extraction is written
  to a private staging folder and renamed into place only when complete,
  and when another process gets there first, its folder is used. A folder
  that has lost files is replaced, not repaired in place. The `Papers`
  folder and stamp of earlier versions are left alone, so an older install
  keeps working beside a new one. Tests +6 (suite 2,172).

### Docs

- **`plot_analysis_map`'s docstring documents `mentioned_countries_override`
  and `focal_code_override`.** The two work only together: given both, the
  map's focal country and colored countries are the ISO codes passed, used
  as given, instead of those found in the parsed analysis, and `focal_role`
  and `extra_mentioned_countries` are ignored; the automatic map passes both.
  The docstring also gives the default title as
  `"Metacoupling Analysis Map: {Country Name}"`, not
  `"Metacoupling Analysis Map"`. No code change.

## [0.2.1] — 2026-10-12

A maintenance release after the documentation audit of 0.2.0.

Highlights:

- **The RAG corpus checked paper by paper**: 421 papers, 219 indexed as full
  text and 202 as paraphrased summaries, each licence traced to the paper or
  its publisher; nine author labels corrected, Newig et al. 2020 added, and
  the embeddings rebuilt. The README states the bundled papers' licences.
- **Grok web search works**: its request now takes the Responses-API shapes
  xAI documents, so Grok runs search natively instead of falling back to
  DuckDuckGo.
- **Indicator LLM helpers** run on the model passed as `model=`, and their
  trace records Anthropic's answer.
- **Citations**: a refined result lists its web sources as turn 1's, and the
  citation sanitizer also runs without a literature corpus.
- **Smaller fixes**: bibliography keywords split on semicolons, install hints
  name `metacouplingllm[viz]`, CI runs the RAG tests, and the documentation
  and docstrings were checked against the code, the data and the paper.

### Fixed

- **Grok web search works: the backend's request was rejected by the openai SDK, so every Grok run fell back to DuckDuckGo.** `GrokWebSearchBackend` passed `max_turns`, `reasoning_effort` and a chat-style `response_format` as top-level arguments to `client.responses.create`; the openai SDK (2.30.0) has none of them and raised TypeError before sending anything, the backend caught it and returned no results, and `search_web` fell back to DuckDuckGo. The request now takes the Responses-API shapes xAI documents: the strict JSON schema in `text.format`, `reasoning={"effort": ...}`, the xAI-only `max_turns` in `extra_body`, and the domain list in the `web_search` tool's `filters`; an `allowed_domains` list replaces the default `excluded_domains`, as xAI accepts only one of the two. The diagnostic web-search count now reads `usage.server_side_tool_usage_details.web_search_calls`, and the citation fallback also reads the `url_citation` annotations the openai SDK returns. Verified live on 2026-10-11: grok-4.7 and grok-4.6 each returned 5 sourced results with 200-400-word summaries (Nature, Ambio, Yale e360, the CRI report), and a full `MetacouplingAssistant` analysis through `GrokAdapter` on grok-4.7 searched natively (10 sources), its structured web extraction accepted 1 receiving system and 2 flows, and the report and abstract completed. The MANUAL's caveat about the defect is removed, and `GrokAdapter`'s docstring no longer names the retired Live Search API. Tests +5, among them a check that the request binds to the real `Responses.create` signature, which the old request fails (suite 1,430; the 1,422 in INTRODUCTION and REPRODUCING predates the three MANUAL examples #159 added).
- **The indicator LLM helpers run on the model passed as `model=` instead of raising TypeError.** Every helper (`define_study`, `check_inputs`, `classify_ambiguous_edges`, `interpret_results`, `write_methods`, and `classify_coupling`'s LLM fallback) added `model=` to `llm_client.chat()`, which the four built-in adapters reject. A built-in adapter is now copied with the requested model (a shallow copy: other settings such as Anthropic's extended thinking carry over, and the caller's adapter is unchanged), and the trace records the model the call ran on; a custom client still receives `model=` on `chat()`. INTRODUCTION and MANUAL describe the keyword as it works. Tests +3.
- **Bibliography keywords are split on the semicolons the entries use.** All 249 keyword fields separate keywords with semicolons (three have a comma inside a keyword), but the parser split on commas, so each paper held its whole field as one keyword; `Paper.keywords` now holds the separate keywords (median 5 per paper, at least 2). `recommend_papers()` rankings barely move, because the scorer's substring test also matched inside the whole field: on three test queries the top 8 kept 8/8, 8/8 and 7/8 papers. Tests +2.
- **CI runs `tests/test_rag.py` again**, including `TestBundledManifestIntegrity`, the check that the bundled embeddings manifest matches the corpus chunks. It was excluded in #4 (2026-05-13) for one failing test that has since been fixed. The docs-capability guard now requires each keyword word to start a word in the docs: the substring test let "RAG" pass on "coverage" while the README never described the RAG corpus. RELEASE_CHECKLIST and INTRODUCTION no longer say CI skips the file. Test +1.
- **Install hints name the package on PyPI**: `pip install metacouplingllm[viz]`, not the pre-rename `metacoupling[viz]`, in the two visualization error messages and 12 docstrings and comments. Test +2 (suite 1,438).
- **A refined result lists the web sources as turn 1's.** Web search runs only in `analyze()`, but the result builder labelled its hits with the current turn: a `refine()` result listed them under `WEB SOURCES (turn 2)` as `[T2:Wn]`, and the keyword annotation appended `[T2:Wn]` tokens, while turn 2 records no web sources and the answer cites them as `[T1:Wn]`. Both now use turn 1. Test +1.
- **The citation sanitizer runs without a literature corpus too.** `sanitize_turn_citations` ran only when a RAG corpus was set, so a web-only or plain run kept out-of-range `[Tk:Wn]` / `[Tk:N]` tokens and the bare `[N]` / `[W1]` ones that the citation rules (always in the prompt) say are stripped. It now runs on every turn, so `result.raw` is the sanitized response in every run, as `AnalysisResult`'s docstring and MANUAL now say. Test +1.
- **`LLMTrace.raw_response` records Anthropic's answer.** With `AnthropicAdapter`, the strict-JSON helpers (`define_study`, `check_inputs` and `classify_ambiguous_edges`, which `classify_coupling`'s LLM fallback calls) read the answer from a forced tool call, and `response.content` holds no text, so the trace recorded an empty response. It now records the tool input as JSON; MANUAL's `classify_coupling` example no longer documents the gap. Test +1 (suite 1,441).
- **`scripts/build_embeddings.py` takes its `--model` default from `DEFAULT_EMBEDDING_MODEL`**, so a plain rebuild after the constant changes encodes the corpus with the new model; RELEASE_CHECKLIST no longer asks for `--model` by hand.
- **The La Paz-Callao denylist row gives the right distance**: the World Bank polygon named Callao has its largest part at Lake Titicaca about 1,000 km from its three coastal parts, not 900 (1,003-1,008 km, measured on the pinned Admin 1 GeoPackage), as `docs/FUTURE_EDGE_AUDITS.md` #14 says. Evidence text only; the edge lists do not change.

### Changed

- **The RAG corpus was checked paper by paper: 421 papers, 219 indexed as full text and 202 as summaries (was 420: 192 / 228).** The April 2026 split rested on Unpaywall's licence data, which proved unreliable; each paper's licence is now traced to its own licence line, the publisher's Crossref deposit or the journal's page or policy. Now full text: three papers whose DOIs had been cut short when read from the PDF (Guo et al. 2021, Kapsar et al. 2022, Laroche et al. 2022); five that Unpaywall misread (Creutzig et al. 2019, Dem et al. 2024, Öhlinger and Lehner 2025, Roux et al. 2023, Tromboni et al. 2021); Wu et al. 2025 (CC BY, not ND); and 18 CC BY-NC-ND papers verified on the published version, which the corpus now ships unaltered (back matter left out) for non-commercial use, as the PMC Open Access Subset distributes such articles. Now a summary: Tang et al. 2026, a paywalled article Unpaywall listed as CC BY. Added: Newig et al. 2020, "Governing global telecoupling toward environmental sustainability" (Ecology and Society, CC BY-NC). Nine papers without a bibliography entry, labelled from their file names, now carry their authors as their bylines print them (the file named "Newig et al. 2020" is Sonderegger et al. 2020; "Chuanglin et al." is Fang et al.); three summaries carry corrected DOIs. `Papers.zip` changed in 40 entries (the other 381 byte-identical); the embeddings were rebuilt (10,970 chunks, from 10,039). The README states the papers' licences: 55 of the 219 full texts are non-commercial only. `scripts/strategy_b_decision.py` ships ND licences; tests pin 421 papers.
- **Citation rule 5 no longer calls the bare grammar "pre-2026".** The bare `[N]` / `[W1]` grammar was replaced in 0.1.3 (2026-05-13); the rule now reads "A token without the `Tk:` prefix is invalid and will be silently stripped by the post-LLM sanitizer". This is prompt text the model sees; the instruction is unchanged.

### Docs

- **Documentation audit at v0.2.0 (#157 README and the release checklist, #158 INTRODUCTION, #159 MANUAL, #160 REPRODUCING, VALIDATION_STUDY and FUTURE_WORK).** The seven documents were checked line by line against the code, the bundled data and the EMS paper draft; each finding was reported by one Claude Sonnet 5.5 agent and upheld by an independent re-check (235 upheld, 1 refuted), the fixes were applied by Sonnet 5.5 agents, and each diff was reviewed by a separate agent and by Claude Opus 5.5. The main corrections: run tracing records the model calls made through the assistant's client, and the two web-stage calls bypass it; the evidence coverage note closes every framework report, not only web-search runs; Grok is described by its `/responses` `web_search` tool; the LLM helpers' real inputs and examples that run as written; the token-usage keys per provider; partners for MFCI / ENP are read from `destination_id` (inbound flows need `partner_col="origin_id"`); the release checklist's manifest behaviour (a stale manifest silently falls back to TF-IDF) and smoke test (the built wheel); REPRODUCING's account of human review (561 of 824 water rows carry a maintainer ruling, 263 rest on two-model agreement) and of toolchain reproducibility. Version-history narratives and PR-number change records left the current-state documents. No code, test or data change. Found by the audit and left for a code change: CI runs `pytest --ignore=tests/test_rag.py`; the docs-capability guard matches "RAG" inside "coverage"; `GrokWebSearchBackend` passes `max_turns`, `reasoning_effort` and `response_format` to `openai`'s `Responses.create`, which rejects them, so Grok runs fall back to DuckDuckGo; the indicator LLM helpers forward `model=` to adapters that reject it; the `.bib` keyword parser splits on commas while the entries use semicolons.
- **Docstrings and comments match the code**: `classify_coupling` (an edge the adjacency table does not list is `T`; `NaN` marks an edge with neither end in the focal system), the literature module (ranked by keyword and title matches, full-text relevance and citation count), `format_comparison` (stacked blocks, not side by side), the Michoacan comment (unaccented names resolve), the disputed overlay (23 of the 24 tracts; the UN Buffer Zone stays unassigned) and the source relabel (10 host polygons, 11 rows, 12 corridors), and the validation sampler (the same bytes only on the same inputs).
- **The indicator docstrings cite MANUAL §16 and §17** (30 references) instead of `docs/metacoupling_codex_prompts_and_formulas_with_llm.md`, a design spec that was never committed.

## [0.2.0] — 2026-10-10

The first release since 0.1.2. Version 0.1.3 was never tagged or published to
PyPI; its changes (under [0.1.3] below) ship in 0.2.0. The development status
moves from Alpha to Beta.

Highlights:

- **Pericoupling databases** built from the World Bank Official Boundaries
  (release of 2026-05-14): 326 country pairs and 8,462 ADM1 border pairs across
  3,374 regions in 196 countries (321 and 8,026 under the default moderate
  standard), with the `de_facto_borders` (disputed areas) and
  `coupling_standard` (stringent / moderate / lenient) toggles. Each of the 824
  water-only ADM1 borders (388 with a fixed crossing, 436 without) rests on
  two-model adjudication (GPT-5.6 Sol research, Claude Sonnet 5 judgment) or a
  maintainer ruling; a preregistered study measured the error rates of the
  automatic decisions as they stood in July 2026 (`docs/VALIDATION_STUDY.md`).
  `scripts/build_all.py` rebuilds the databases in one command.
- **Quantitative indicators** (`metacouplingllm.indicators`): Metacoupled Flow
  Shares, Metacoupled Flow Evenness, the Metacoupled Flow Concentration Index
  and the Equivalent Number of Partners, computed deterministically from a flow
  table, with optional LLM helpers that return an `LLMTrace`.
- **Qualitative workflow**: native web search for OpenAI, Anthropic, Gemini and
  Grok (DuckDuckGo fallback), structured web extraction on by default, evidence
  coverage notes, adjacency validation of the model's coupling classification at
  country and ADM1 level, `result.abstract`, Markdown and Word export, and
  built-in run tracing.
- **Literature**: RAG over 420 papers (192 full text, 228 structured summaries)
  with BGE-base embeddings by default. Each of the 265 bibliography entries goes
  to one bundled paper; all 265 were checked for DOIs and author names, and
  titles and journal names were corrected where they carried markup or
  file-name artifacts.
- **Example**: `examples/fishing_eez/` reproduces the regional tables of the
  fishing example in the EMS paper.
- **Breaking changes**: the legacy `post_hoc` RAG mode and `annotate_citations`
  are removed (PR #38); web-search results carry `model_summary` instead of
  `snippet`; and the pre-0.1.3 citation API is gone (see [0.1.3]).

The detailed entries follow.

### Added

- **One rule for every shipped water-only row: all 866 put to it, 286 ruled by the maintainer, 42 leave the water-only set (water-only 866 → 824 = 388 / 436; ADM1 8,463 → 8,462; moderate 8,015 → 8,026; stringent 7,597 → 7,638; ADM0 moderate 320 → 321, stringent 300 → 307).**  The adjudication rule (a row stands on its latest two-model record only if both passes said water-only at high confidence with nothing flagged; otherwise it needs a maintainer ruling) had been applied to each campaign's new rows, never to the rows already shipped.  Campaign `ua1` (`build_data/water_screen_rebuild/uniform_acceptance/SPEC_ua1_uniform_acceptance.md`, approved 2026-10-02) applied it to all 866 rows and their fixed-crossing flags.  The 438 rows that stood on both passes at high confidence were judged again first, since Standard M had never been applied to them (19 fail it) and their judges had not been blind: Claude Sonnet 5 judged all 438 again, blind to every earlier verdict (two first runs, served Claude Sonnet 5.5 for the alias 'sonnet', were discarded, and the model is pinned), and the 381 on which both passes then said water-only were judged once more with the web allowed, by judges using web search and fetch only.  The 63 crossing judgments of 2026-10-02, also served Sonnet 5.5, were run again on Sonnet 5 (58 the same, 5 changed).  On 2026-10-04 the maintainer ruled the 286 rows the rule did not close and the 5 changed crossing flags: 244 water-only (70 row by row, 174 by exception), 41 not water-only, and La Paz↔Callao not adjacent (denylisted, `docs/FUTURE_EDGE_AUDITS.md` #14); a fixed crossing on four flags, none on Kayunga↔Mukono.  Tier A is now every row with a maintainer ruling on record (tiers 332 / 238 / 296 → 561 / 119 / 144; tier B stays inside the validation study's frame).  ADM0 roll-ups 26 → 19 (CHN↔PRK, CMR↔GAB, DEU↔LUX, FIN↔SWE, GRC↔TUR, MOZ↔TZA and MRT↔SEN each have a border that is not water-only); the denylist 6 → 7.  The 63 crossing clauses of 2026-10-02 now name Sonnet 5.5 and add the Sonnet 5 re-run.

  Docs: the manuscript (the counts; the rule sentence, which no longer exempts rows already shipped; what the judges saw), METHODS (the counts; the adjudication design's tally and its one exception, the two placeholder-unit rows; a `ua1` record; the `jr1` record's model; a claim of 2026-09-01 on dry shares corrected; the lake list), PROVENANCE, REPRODUCING, INTRODUCTION, MANUAL (the default ADM0 count, 320 → 321), the edge-audit register (#14), FUTURE_WORK (§1, now resolved) and the bridge methodology's status notes and §11; the engine and loader docstrings, the tests' stated counts (the tier-B test now pins the frame's rows without a ruling) and `scripts/build_all.py` EXPECTED.  Checks: build_all OK; the rule on the shipped rows, open 0 and crossing departures 0; completeness 0 open in every band; attributability 824/824; the manuscript guard 87/87; the full test suite, 1,389 passed.

- **The rejections the adjudication rule sends to the maintainer put before the maintainer; 63 borders accepted as water-only (water-only 803 → 866 = 418 / 448; moderate 8,046 → 8,015; stringent 7,660 → 7,597).**  The rule lists a rejection below high confidence for the maintainer and sends every disagreement to a ruling, but the 2026-07 run of the water screens had closed its rejections on the judgment alone: 126 pairs that the GPT-5.6 Sol research found water-only and the Sonnet-5 judgment did not, and 338 flagged rejections that were never listed.  The gate of the September campaigns was applied to the July verdicts as frozen, with no model run again (`build_data/water_screen_rebuild/july_rejections/SPEC_jr1_july_rejections.md`, approved 2026-10-02), with a deterministic gap measurement and a map for each disagreement: the maintainer ruled 59 water-only and 66 not, kept Gävleborg↔Västmanland as an ordinary edge (`docs/FUTURE_EDGE_AUDITS.md` #17) and did not override the 338.  An audit of every rejected nomination of the edge screens and of the corridor census then applied the rule to each pair's verdicts rather than to the bucket its campaign had printed (2,790 rejections): 35 more had no ruling where the rule needs one, and 238 flagged rejections had never been listed or had no recorded answer.  The maintainer ruled on the 35 (four water-only; 28 not; two census pairs with water between the units but no edge, #18 and #19; one not adjacent, #20) and did not override the 238.  The 63 accepted borders are existing edges that had no flag; their fixed-crossing flags were set by the four-layer procedure (the screen run on them that day, blind GPT-5.6 Sol research, the location test, Sonnet-5 adversarial judgment with 63 agents, and the maintainer adopting the passes' common answer on 62 and ruling the one split): 32 with a fixed crossing, 31 without.  In the second tranche three water names were set after a check against OpenStreetMap's named waterways: Kasaï↔Kwango follows the Lushiko, as DRC Organic Law 15/006 defines it, not the Loange that both earlier passes had named.  Every rejected nomination now meets the rule: of 2,786, 1,864 were rejected by both passes at high confidence with nothing flagged, 674 were listed and not overridden, and 248 rest on a maintainer ruling.  Tier A 269 → 332; edges 8,463 and ADM0 unchanged (326 / 320 / 300; 26 roll-ups, 20 / 6; the eight accepted cross-border rows leave their country pairs mixed); completeness 0 open; attributability 866/866.  Docs: METHODS (the pipeline counts, the rule's tally of the rejections, a `jr1` record and the `has_bridge` paragraph; two stale figures corrected on the way, the creek band's shipped rows stated as 50 where 49 have shipped since 2026-09-29, and the later rows given once as 507 beside 506), PROVENANCE (the counts and the way classes behind the bridged flags, 364 of 375), REPRODUCING, INTRODUCTION, the edge-audit register (#17 to #20) and the bridge methodology's status note; the loader and engine docstrings, the tests' stated counts and `scripts/build_all.py` EXPECTED.  A second check of the documents (`build_data/water_screen_rebuild/july_rejections/doc_scan_jr1.py`) corrected four more statements: PROVENANCE's lake count (11 of the 115 lake pairs have a fixed crossing, not 10 of 114); the July run's gate, which METHODS and PROVENANCE described as human map verification of every medium-confidence verdict, now described as it was (medium-confidence acceptances map-verified; the run's disagreements and flagged rejections reached the maintainer on 2026-10-01/02); the process notes' auto-accept policy, which now states the listing rule for rejections; and the drafts' table cell on the judgment pass (told the flag, or that there is none yet).

- **METHODS: the screens' counts stated as run (docs only).**  METHODS had counted both screens on the database as it stood after their own findings were applied; the maintainer found that unreasonable (2026-09-30), and both are now stated as run.  (1) The corridor census: after Samukh↔Yevlakh was added as a land border, the census was stated less that pair (23,484 pairs, 79 point contacts, bar sensitivity 466 to 356 nominations), because a re-run of the census script on the new edge list skips it.  The pair is one of the census's own nominations, and the 26 water borders the census led to were never taken out of its counts in the same way.  Section 8 and the `cc1` record now state the run's record (`census_cc1.csv`): **23,485** pairs with the **80** that meet only at a point and **368** nominations, of which 26 are water-only borders, one is the land border Samukh↔Yevlakh and 341 were rejected (bar sensitivity 467 to 357).  The 23,484 pairs and 367 nominations of the entry two below are the earlier convention.  (2) The edge screens: their figures were counted over the 8,420 edges that remain, without the six contacts the screens had nominated and the adjudication removed (the denylist).  They are now counted over every pair with a border arc, **8,426** = the 8,420 edges and the six false contacts; all six were measured by the screen record's own method (`build_data/water_screen_rebuild/false_contacts/`, where Franche-Comté↔Bern reproduces its row of the record), and all six are nominated: **3,291** pairs nominated = 777 water-only + 6 false contacts + 2,508 rejected.  (3) The census's bar: METHODS said every bar from 0.55 to 0.90 keeps the 26 shipped non-touching rows nominated.  That test moves the share rule's bar alone, and the census uses its 0.80 a second time, as the coverage a crossing needs in the stretch rule.  `corridor_census_exact/bar_sensitivity_cc1.py` re-measures the 1,622 pairs within the stretch rule's 5 km reach at each bar (every one reproduces its row of the record at 0.80), and section 8 states both results with the nominations: share bar alone, 467, 439, 411, 393, 379, 368, 362 and 357, all 26 nominated throughout; both together, 593, 535, 481, 440, 396, 368, 346 and 321, all 26 up to 0.85 and Bến Tre↔Trà Vinh lost at 0.90 (its covered stretch shortens from 3.7 km to 0.75 km).  No data change; the decisions are logged in `SPEC_cc1_corridor_census.md` and `SPEC_ca1_crossing_adjudication.md`.

- **Every fixed-crossing flag adjudicated by the two-model design of the water-only judgment; 43 flags changed, one contact denylisted, one border found partly land (ADM1 8,464 → 8,463; water-only 805 → 803 = 386 / 417; moderate 8,067 → 8,046; stringent 7,659 → 7,660).**  The water-only status of every row rests on GPT-5.6 Sol research, Sonnet-5 adversarial judgment and maintainer rulings, but the crossing flag (`has_bridge`, which the default `moderate` view reads) did not: layers 2 and 3 of its four-layer record depended on when a row entered the table — the June round's agents (models unrecorded), Sonnet-5 web research and rechecks for the 387 July rows, the folded earlier rows' own checks, both passes of a September campaign — and 540 of the 805 flags had no GPT-5.6 Sol input.  Every flag was adjudicated by the water-only re-adjudication's logic (`build_data/water_screen_rebuild/crossing_adjudication/SPEC_ca1_crossing_adjudication.md`, approved 2026-09-27): the OpenStreetMap screen record of 2026-09-24 and 2026-09-27 as context, blind GPT-5.6 Sol research committed to yes or no (805/805 valid after a redo of seven coordinates), the location test on every yes, Sonnet-5 adversarial judgment told the flag and without the web (805 agents), and the gate A 50 / B 48 / C 285 / D 422.  The maintainer ruled on all 98 A and B rows on maps ("They have a fixed crossing" meaning at least one) and did not override C: 32 flags removed, 16 of them between Ugandan districts and one Södermanland↔Uppsala, whose Hjulsta Bridge lands inside the World Bank's Uppsala polygon, 2.9 km from Södermanland; 11 added.  Hamgyong-bukto↔Primorsky keeps its crossing on the World Bank's divisions: the layer has no Rason unit, and the Tumangang–Khasan bridges land inside its Hamgyong-bukto, so the North Korea–Russia roll-up stays bridged.  Two rulings reach beyond the flag: Franche-Comté↔Bern is not adjacent (a corner at Biaufond; the World Bank's 0.82 km contact goes to the denylist, `docs/FUTURE_EDGE_AUDITS.md` #16, denylist 5 → 6), and Cuscatlán↔San Vicente is mixed with land in the north, so it leaves the water-only set and stays an ordinary edge (reversing the 2026-09-14 ruling).  Every row's `source` now ends with its two-model verdict and outcome; the per-row record is `ca1_verdicts.csv` and the rulings `ca1_rulings.json` (`freeze_rulings_ca1.py`, `ship_ca1.py`).  Tier A 270 → 269, tier C 297 → 296; ADM0 unchanged (326 / 320 / 300; 26 roll-ups, 20 / 6); the edge screens' population 8,421 → 8,420; completeness 0 open; attributability 803/803.  On the adjudicated flags the crossing screen's agreement with the flags is highest and flat from 25 to 100 m rather than to 250 m, as METHODS and REPRODUCING now state.  Tests: the stated counts, the denylist set and the Hjulsta Bridge example (`tests/test_adm1_pericoupling.py`, `tests/test_apply_overlays.py`); `scripts/build_all.py` EXPECTED.

- **The corridor census measured by length, point contacts included: two water borders and one land border added (ADM1 8,461 → 8,464; water-only 803 → 805; moderate 8,065 → 8,067; stringent 7,658 → 7,659).**  A review of the census found five defects: the 80 pairs that meet only at a point were never measured; caps of 3,000 samples and 200 transects per side bound for most pairs; the lake-plus-river sum capped at 1 was not the union the edge screens use; HydroLAKES entered only from 0.25 km²; and the facing band was set by the single narrowest point, so a pair touching at one end and facing across a river farther along was judged on the corner alone. The re-derived census (`build_data/water_screen_rebuild/corridor_census_exact/`, specification `SPEC_cc1_corridor_census.md`, approved 2026-09-27) takes every non-edge pair within 100 km on the ground, the point contacts included (23,407 → 23,485), and measures each transect's length inside the union of the edge screens' four layers at their base widths (Natural Earth rivers 2.5 km, lakes 125 m, HydroRIVERS and HydroLAKES 500 m); a pair is nominated at the union bar 0.80, by the presence rule (gap ≤ 1 km) or by a new stretch rule (gap ≤ 5 km: covered crossings following one another for more than 1 km along an outline); the wide variant is dropped. The share is a proximity indicator that nominates pairs for review, not the share of a border that is water, and the widths are screening tolerances: the documents that called the 500 m HydroRIVERS width a positional accuracy now call it one 15 arc-second cell at the equator (METHODS, REPRODUCING, PROVENANCE). Checks: on gd1's own transects the method reproduces the old record (median difference 0.0003; the two pairs beyond 0.05 trace to gd1's sample weighting), and every gap is equal to the metre. The run nominated 368 pairs: all 24 shipped non-touching rows, 220 of the 242 earlier nominations (the 22 lost were nominated only by the dropped wide variant, all adjudicated, none shipped) and 148 new ones, 122 without a two-model record, which went through the standing two-pass (blind GPT-5.6 Sol research, water-only on 5; Sonnet-5 adversarial judgment, 122 agents, water-only on 3; gate A 2 / B 4 / C 27 / D 89, no override). Maintainer map rulings: Flores↔Río Negro within the Río Negro (Palmar Reservoir, about 1.7 miles, no fixed crossing) and Bến Tre↔Trà Vinh across the Cổ Chiên (Cầu Cổ Chiên) accepted as water-only borders (tier A; `border_km` 2.7 from the ruling and 16.6, the facing arc); Samukh↔Yevlakh, whose World Bank polygons meet only at a point, adjacent across a mixed land and Mingachevir Reservoir border of about 15 km, added as an ordinary edge (`land_gap_overlay_pairs.csv`, 4 → 5); Jõgeva↔Pskov kept out on the 2026-07-22 ruling. Counts: water-only 805 (408/397), 26 of them between non-touching units (23 river / 3 lake, 7 bridged); tier A 268 → 270; ADM0 unchanged (326/320/300, 26 roll-ups); attributability 805/805 (`census_cc1.csv` is now the census's record; Samukh↔Yevlakh, once an edge, leaves it: 23,484 pairs, 367 nominations). Docs: METHODS (construction, ledger, section 8's census description and a `cc1` record), PROVENANCE, REPRODUCING, INTRODUCTION, the loader and engine docstrings; tests and `build_all` EXPECTED moved.

- **The deterministic rejection rule dropped: the 269 edges it closed adjudicated by the two models, none water-only; the cross-type union at every ladder width (no data change).**  The July hybrid auto-reject rule closed, without any model looking, an edge nominated only by a wider Natural Earth river rung (5 to 20 km) whose share at every layer's base width (Natural Earth rivers 2.5 km, lakes 125 m, HydroRIVERS and HydroLAKES 500 m) is below 0.20. It held for 269 edges on the current screen record, and it could miss a border that only the wider rungs see: the Orinoco border Anzoátegui↔Bolívar, shipped water-only, was first nominated at 10 km and reaches 0.24 at best at a base width (HydroRIVERS). Maintainer: "Adjudicate all 269 (Recommended)". The 269 (207 domestic, 62 cross-border; none with a two-model verdict, checked against the campaigns' research inputs rather than the July audit queue, which lists the rule's rows too) went through the standing two-pass: blind GPT-5.6 Sol research (269 of 269 valid; water-only on none) and Claude Sonnet 5 adversarial judgment (269 agents; water-only on none); gate A 0 / B 0 / C 22 / D 247, maintainer: "No override". The completeness check no longer lets the rule's ledger close a nomination: every nominated candidate carries a two-model verdict. At the maintainer's request the cross-type union takes the widest rung of each Natural Earth ladder (rivers 20 km, lakes 1,500 m; HydroRIVERS and HydroLAKES 500 m; bar 0.80), so it combines the layers at every width the ladders measure: union nominations 1,144 → 2,045 (accepted among them 723 → 744), one new candidate (Plužine↔Šavnik, already adjudicated, not water-only), edges nominated by any screen 3,285 → 3,286; attributability 803/803. No shipped row changes. Specification and record: `build_data/water_screen_rebuild/rule_rejections/` (`SPEC_mr1_rule_rejections.md`, `run_screens_mr1.py`, `build_queue_mr1.py`, the gate, `mr1_rulings.json`).

- **The build's stages: every water-only row applied in Stage 3 from one reviewed file, the denylist in Stage 4 (no edge, flag or count change).**  The stages are the order in which the build applies its inputs, and the water-only rows sat in three stores: the 298 rows of the first classification in `build_data/bridge_classified_authoritative.csv`, which the geometry build read in Stage 3, and the 481 + 24 rows added from the 2026-07 water screens onward in `rescreen_water_overlay_pairs.csv` and `rescreen_gap_overlay_pairs.csv`, which the correction engine applied in Stage 4.  The split recorded when rows were found, not a difference in method: every row is nominated by the current screens, adjudicated by the two-model design and flagged by the same four-layer crossing pipeline.  The five contacts that the water adjudication found not to be borders were a constant of the build script, applied in Stage 1.  Maintainer: "I prefer the option B, and please don't forget to move the 5 pairs to stage 4, also change the the repository docs."; after a reviewer's-view discussion of a three-stage alternative, "Keep option B".  The stages are now: (1) geometry — exact contact, the source-relabel and the unit merge, 8,422 edges; (2) de facto — +16, 8,438 edges, written by `scripts/build_pericoupling_db.py` with the five denylisted contacts still among them; (3) water — `scripts/apply_overlays.py` applies `data/water_classification_pairs.csv` (803 rows), flagging 779 existing edges water-only and adding the 24 water borders between units that do not touch (column `adds_edge`; maintainer: "Stage 3 (Recommended)"), 8,462; (4) edge corrections — +4 land-gap borders, 8,466, then −5 contacts listed with their evidence and ruling in `data/denylist_pairs.csv`, 8,461.  The ADM0 roll-up (26 pairs) is computed once, after Stage 4.  The water file carries for each row the codes, names and ISO codes, `water_type`, `water_body`, `has_bridge`, `adds_edge`, `border_km` (the 24 added rows only), `adjudication`, `verification_tier` and `source` (the provenance record, verbatim; for the 298 first-round rows the old base file's note followed by its crossings where recorded); the old base file's country names and its first-round `border_km` and `ne_cov` are not carried.  Deleted (git history keeps them): `build_data/bridge_classified_authoritative.csv` (maintainer: "Delete it (Recommended)"), `rescreen_gap_overlay_pairs.csv` and `rescreen_water_overlay_pairs.csv`.  Code: `build_pericoupling_db.py` runs Stages 1–2 only (`--bridge-csv`, `write_water_separated_manifest` and `_ADM1_FALSE_POSITIVE_DENYLIST` removed); `apply_overlays.py` runs Stages 3–4 and stops on a denylisted pair that is also a water or land-gap row; `build_all.py` pins only the four GeoPackages, and `--full` stops if a denylisted contact is absent from the geometry output; `draw_validation_sample.py` reads the water file (the validation sample's population holds the same 239 rows, so the draw is unchanged).  Shipped data: the edge list has the same 8,461 rows with the same values, its last 28 rows reordered (the 24 water borders now precede the 4 land borders); the water table has the same rows in the same order, and its `note` column now reads "water-only border on a shared edge (edge screens; two-model adjudication)" (779 rows) or "water-only border between non-touching units (corridor census; two-model adjudication)" (24 rows) (maintainer: "Rewrite without 'rebuild' (Recommended)"); every count is unchanged (moderate 8,065, stringent 7,658; 803 = 407 / 396; ADM0 326 / 320 / 300; tiers A 268 / B 238 / C 297 — tier B stays the preregistered validation study's frame).  A full regeneration from the pinned GeoPackages (`build_all.py --full`, 12/12 counts; the geometry step wrote 8,438 edges with every denylisted contact present) reproduces the four shipped files byte for byte, and the country matrix and the de facto manifest are unchanged (`build_data/stage_order/st1_full_regeneration_compare.txt`).  "Rebuild" is removed from the prose of METHODS, PROVENANCE, REPRODUCING and the script docstrings (maintainer: "I prefer prose only."); folder names, older entries of this file and the per-row `source` records keep it.  Specification and record: `build_data/stage_order/` (`SPEC_st1_stages.md`, `make_st1_files.py`, `compare_full_regeneration.py`).

- **The disputed areas' de facto administrators taken from Natural Earth; three province pairs added (ADM1 8,458 → 8,461; moderate 8,062 → 8,065; stringent 7,655 → 7,658).**  The World Bank's disputed-area (NDLSA) layer names no administrator for its 24 tracts (`SOVEREIGN` empty, `WB_STATUS` "Non-determined legal status area"), and the build's table `_NDLSA_TRACT_ADMIN` was authored: it left six tracts unassigned (three with no single administrator — No Man's Land, Abyei, the UN Buffer Zone — and the three island tracts, which touch no unit), and it assigned the tract named Karakoram Range, which is the Shaksgam Valley, to Pakistan.  The maintainer asked for one rule for all tracts ("Why not assigned them? ... why not using unified rules?"; "assigning the 3 island and look into the Karakoram tract.").  Each tract is now assigned, whole, to the administrator that Natural Earth v5.1.2 (the latest release, 2022-05-13; `ne_10m_admin_0_disputed_areas` first, `ne_10m_admin_0_countries` for the rest of the tract; zip SHA-256 in `PROVENANCE.md`) records for the largest part of it; a part outside every Natural Earth polygon is left out of the count, a dependency counts for its sovereign, and a tract whose largest part has no administrator the World Bank lists as a country stays unassigned.  There are no exceptions (maintainer: "Remove the exception (pure majority)"): Western Sahara goes to Morocco whole although Natural Earth records its eastern third (33.5%) as self-administered, Jammu and Kashmir to India whole (the Siachen Glacier, 1.9%, is recorded with claims only), the Ilemi Triangle to Kenya whole (a 17 km² area inside it, 0.5%, recorded as South Sudanese).  Result: 23 of the 24 tracts assigned; only the UN Buffer Zone is not (Natural Earth: UN zone or Northern Cyprus for 89%).  Changed: Karakoram Range Pakistan → China ("Admin. by China; Ceded to China by Pakistan; Claimed by India"); Lapthal and Shipki Pass China → India (83.5% and 54.5%); No Man's Land → Israel; Abyei → Sudan; British Indian Ocean Territory, the Falklands and South Georgia & the South Sandwich Islands → the United Kingdom (no pair).  Kauirik stays with China by majority (57.0%; Natural Earth's "Samdu Valleys" record, administered by India, covers 42.1%; maintainer: "I agree with the the majority rule, including Kauirik staying with China").  The build's check now requires every assigned tract to touch its administrator's territory (its own polygon or another tract assigned to it) unless the tract touches no unit at all (the islands), in place of the check that one tract per administrator touches it; a restored country border is measured between the two countries' de facto territories (maintainer: "Between de facto territories (Recommended)"), so China–Pakistan is 455.1 km (491.2 km with the Karakoram Range on Pakistan's side; measured against China's standard polygon it would be 219.9 km, leaving out the Karakoram crest between Gilgit-Baltistan and the Shaksgam Valley); a country row keeps listing all its administrator's tracts (maintainer: "All the administrator's tracts"; Israel–Syria gains "No Man's Land", 79.1 km); Morocco–Mauritania is unchanged.  The province lists of the tracts whose administrator changed are that country's World Bank provinces touching the tract (Lapthal IND035, Shipki Pass IND014, Karakoram Range CHN028, No Man's Land ISR001/ISR003, Abyei SDN012/SDN013; none for the islands).  Measured before the change with the build's own derivation and adopted by the maintainer ("Adopt all (Recommended)"): three province pairs join the de facto overlay — Jerusalem (ISR003)↔Ramallah (PSE013) across the Latrun no-man's-land, 12.4 km; Southern Darfur (SDN012)↔Warrap (SSD010), 47.8 km, and Southern Kordofan (SDN013)↔Warrap, 34.2 km, across Abyei; none leaves.  Data: `pericoupled_adm1_edge_list.csv` +3 rows (8,461; 3,374 regions, 196 countries); `disputed_overlay_pairs.csv` 16 → 19 rows (3 country + 16 province pairs; the China–Pakistan length and the Israel–Syria label); the ADM0 matrix unchanged (326 / 320 / 300); the strict view (`de_facto_borders=False`) unchanged (8,445); no water row changes (803 = 407 / 396; a de facto edge has no border arc).  The corridor census takes only pairs that are not edges: the three pairs leave its population (23,410 → 23,407), and Jerusalem↔Ramallah, nominated by its short-gap presence rule (a 422 m gap) and rejected in the nt2 two-pass as a dry gap, leaves its nominations (243 → 242).  Build: `_NDLSA_TRACT_ADMIN`, `_NDLSA_TRACT_ADM1` and `derive_disputed_overlay` in `scripts/build_pericoupling_db.py`; `build_all.py` expects 8,461 / 8,065 / 7,658; tests `test_tract_administrators_follow_natural_earth` and `test_overlay_pairs_across_abyei_and_latrun`; `docs/ndlsa_tract_audit.csv` regenerated with Natural Earth's record and share for each tract (`build_data/ndlsa_ne/make_tract_audit.py`).  A full rebuild from the pinned GeoPackages (`build_all.py --full`, 12/12 counts) differs from the shipped files by exactly these rows; `PeriTelecoupling_clean.csv` and `water_separated_pairs.csv` are byte-identical, and the correction layer is a byte-stable no-op on the new data (`build_data/ndlsa_ne/da1_full_rebuild_compare.txt`).  The mapping describes de facto administration for a connectivity dataset; it is not a sovereignty claim.  Specification and record: `build_data/ndlsa_ne/` (`SPEC_da1_defacto_administrators.md`, `ne_admin_of_tracts.*`, `measure_ne_overlay.*`).

- **The crossing screen's width measured on the ground; one crossing added (water-only 803 = 407 / 396; moderate 8,061 → 8,062).**  Layer 1 of the fixed-crossing pipeline counted an OpenStreetMap bridge way when it intersected both units' polygons buffered by 0.0012° — a default of the June classifier, 133 m north–south but 133·cos φ m east–west (55 m on the northernmost shipped row).  It now counts a way that comes within 100 m of both units' polygons, measured on the ground (an azimuthal-equidistant frame centred on the way; likewise the tunnel, dam-top, dyke and embankment ways of bridged rows).  No mapping standard sets such a width; a read-only dry run over the 803 rows (26,831 bridge ways measured) set it: the screen's disagreement with the reviewed flags is flat from 25 to 250 m (100–108 rows) and rises on both sides, the bridged rows whose nearest bridge way falls short of a unit fall short by a median of 94 m, and of the round values tested 100 m reopens the fewest settled rows.  The dry run also found that the 2026-09-15 screen had reported no bridge way on four rows whose ways existed unedited: its Overpass client accepted any HTTP-200 answer, and Overpass reports a query that ran out of time inside such an answer.  The client now counts an answer only if it reports no error (on the re-run it rejected one, Illinois↔Iowa, 0 elements), the search reaches every way within 1 km of the border, and the location test locates its two distances on the ground (no outcome changes on the 89 located rechecks on record).  Re-run over all 803 rows (OpenStreetMap as of 2026-09-24) and validated way by way against the dry run, the screen agrees with the shipped flag on 700 rows; 97 of the 103 others already carry an adversarial recheck; 7 went to the GPT-5.6 Sol recheck (the 6 without one, plus Panamá↔Panamá Oeste under the way-class rule applied to the new record, its trunk-road way 117 m from one unit): 6 confirmed their flags, and Gambela↔Pibor Administrative Area across the Akobo was upgraded on a maintainer ruling — the Raad Bailey road bridge (100 m, built in 2010; WFP Logistics Cluster), 16 m from the shared border.  Data: `build_data/bridge_classified_authoritative.csv` 1 flag (base 105 / 193) + a `cw1` clause on its 3 rechecked rows, SHA-256 re-pinned (`d898f739…6f649d5`, LF-normalised) in `build_all.py`, `PROVENANCE.md`, `REPRODUCING.md`; `rescreen_water_overlay_pairs.csv` a `cw1` clause on 4 rows; `water_separated_pairs.csv` the base flag; `build_all.py` EXPECTED moved; `build_all.py` OK (byte-stable no-op); a `--full` rebuild from the pinned GeoPackages reproduces the four files it builds (the ADM1 edge list, the ADM0 matrix, the disputed overlay and the water table) byte for byte.  Docs: METHODS (`has_bridge` paragraph, a `cw1` paragraph, current counts), PROVENANCE, REPRODUCING (the layer-1 rule and its basis, expected counts), BRIDGE_CLASSIFICATION_METHODOLOGY status note, INTRODUCTION.  Record: `build_data/water_screen_rebuild/crossing_width/` (specification `SPEC_cw1_crossing_width.md`, tracked like the ba1 and gd1 specifications; `cw1_rulings.json`, `cw1_maintainer_rulings_2026-09-24.txt`).
- **Every screen distance measured on the ground; the corridor census within 100 km on the ground (no data change).**  The edge screens measured every distance on the ellipsoid but located the nearest point of a feature in plain degrees, which overstates the distance to an obliquely running feature (by up to 88–106% at 60–70° on a 13,372-pair test), and the corridor census chose its candidates within 0.9° (100.2·cos φ km east–west).  The nearest point is now located in a local frame in which a metre east equals a metre north (beyond 2.5 km, in an azimuthal-equidistant frame centred on the point) and measured with `GEOD.inv`; the border arc's facing test measures its width and reciprocity the same way and no longer lets rounding decide its midpoint test (a chord shorter than 1 m is contact and stays in the arc; a point within 2×10⁻⁷° of a stretch already in the arc only repeats it); the corridor census reads the build's polygons and takes every pair within 100 km of each other on the ground, 23,410 pairs (20,653 before), measuring each pair in an azimuthal-equidistant frame (a pair the build's polygons join at a single point while the World Bank polygons keep it apart, two pairs, is measured on the World Bank polygons).  Edge screens: 3,285 edges nominated (3,248), 43 new, 6 no longer, every shipped row still nominated (779/779); census: 243 pairs nominated (245), all 24 shipped rows again.  The 44 nominations without a two-model record (29 new edge nominations, 4 auto-reject ledger rows whose rule no longer holds, 11 census pairs) went through the standard two-pass: GPT-5.6 Sol research and Sonnet-5 adversarial judgment found water-only on none, gate A 0 / B 0 / C 8 / D 36, maintainer: no override.  **No shipped row changes** (edges 8,458; water-only 803 = 406/397; moderate 8,061; stringent 7,655); completeness 0 open in every band, attributability 803/803.  `docs/METHODS_adjacency.md` (§2.5, §8 and a `gd1` section), `docs/REPRODUCING.md` and `src/metacouplingllm/data/PROVENANCE.md` describe the rule; specification and record in `build_data/geodesic_distances/` (`SPEC_gd1_geodesic_distances.md`, whose change log lists every implementation defect and maintainer decision).
- **CHANGELOG, METHODS and PROVENANCE checked against the data at each commit (docs only).**  Every database entry of this file was compared with the shipped data at the commit that made the change and at its parent (36 data commits, `build_data/doc_checks/changelog_counts_by_commit.py`): every headline count agrees.  Six statements were corrected: the source-relabel moves eleven strips of ten host polygons (the `sr1` entry said ten strips); the rg1 fold removed two edges, not three; the nine arbitrated b2 rows are seven of the eight Latvia/Lithuania pairs and the two placeholder contacts; batch b2's first 76 flags split 57 domestic / 19 cross-border (not 65 / 25); the 17 hydro-water rows shipped 5 bridged / 12 not (6 / 12 once the Uruguay River was folded in); and the disputed-areas layer's sovereignty field is empty for every tract, not absent.  METHODS and PROVENANCE said all 715 creek-band edges had been set aside on 2026-07-10: 714 were, and the 715th was an edge no screen population held.  No data change.

- **Database documentation checked against the code and the shipped data (docs only).**  Two full reads of METHODS, PROVENANCE, REPRODUCING and the database parts of INTRODUCTION and MANUAL, each procedural sentence traced to the script that implements it and each figure recomputed from the shipped data or measured on the build's polygons.  Stage 3 reads only the reviewed bridge classification (the build reads no Natural Earth layer); contiguity is exact contact, and `SNAP_TOL_DEG` (the disputed-tract and relabel-owner touch tests) plays no part in it; REPRODUCING's correction layer is three manifests of 509 rows (28 edge-restoring, 481 flags) and its census description is the 2026-09-10 rule; the median inter-vertex spacing is about 5.4×10⁻³° (~600 m), not 3.9×10⁻⁴°; the sub-tolerance offsets re-measured on the build's polygons (Anguilla 1.3 m, Ethiopia–Sudan 31 m, the Dominican pair 39 m; the Namibia–Zimbabwe ADM0 gap ~135 m); counts brought to the shipped data (four land-gap rows, 505 overlay rows, five denylist entries, two lake-only country pairs, six roll-ups completed by the rescreen-water overlay, an attributability enumeration summing to 803).  No data change.  (#132)

- **One border arc for every edge screen; one row returns to the water-only set and three leave it (water-only 805 → 803 = 406 / 397; moderate 8,061 unchanged; stringent 7,653 → 7,655).**  The edge screens had each defined the shared border their own way.  The Natural Earth ladders sampled the exact shared line unmerged (a median of 70 pieces per edge, each with its own three or more points), so a share was weighted by how finely the line happened to be cut.  The HydroRIVERS and HydroLAKES screens sampled one unit's outline within 10⁻³° (about 111 m) of the other, a band that added 4,932 km beyond the exact line, most of it third-unit borders at the tripoints and coastline, though also 273 edges' river channels that the Ocean Mask cuts out as sea.  All of them read the raw World Bank polygons, which the build relabels and merges, so Kajiado↔Kilimanjaro and Narok↔Mara had never been screened, and the records rounded shares to two decimals.  Campaign `ba1` replaces them with one rule, frozen in a specification before any measurement (maintainer approval 2026-09-21): the screens read the build's own polygons; an edge's **border arc** is the exact shared line with its pieces merged, the stretches where the polygons overlap, the 5×10⁻⁴° band of the four land-gap pairs, and **facing stretches** where the two outlines face each other across a gap of at most 1,000 m (not on or across a third unit's outline, reciprocal, the chord's midpoint inside neither unit); each piece is sampled at equal geodesic intervals shorter than 500 m; shares are exact.  The four screens keep their widths and bars and are joined by a **combined river** screen (within 2.5 km of a Natural Earth river or 500 m of a HydroRIVERS reach; bar 0.50), a **combined lake** screen (125 m of a Natural Earth lake or 500 m of a HydroLAKES polygon; 0.40) and a **cross-type union** (0.80).  Measured blind: 3,248 edges nominated (3,257 before); 75 new nominations, 61 of them without a two-model record; three shipped rows nominated by no screen; two rows that left the set on 2026-09-21 nominated again.  The maintainer's map check of a 96-row sample found nothing to correct.  The 63 pairs went through the standard two-pass (blind GPT-5.6 Sol research, Sonnet-5 adversarial judgment; gate A 0 / B 2 / C 16 / D 45) and the maintainer ruled the two disagreements after a gap measurement and a reading of the cited sources: **Lekoumou↔Niari water-only** (it returns, with no fixed crossing: the bridges the research named lie inside Niari on the World Bank map) and **Garissa↔Wajir mixed** (not water-only).  The three unnominated rows (Chiba↔Tokyo on the Edo River, Montevideo↔San José on the Santa Lucía, Haiphong↔Quảng Ninh on the Đá Bạch–Bạch Đằng) leave the water-only set under the removal rule set with the specification; the edges stay, and `docs/FUTURE_WORK.md` §4 lists them.  Hai Duong↔Quang Ninh, re-adjudicated, stays out.  Counts: water-only 803 = 406 with a fixed crossing / 397 without; river 689 (394 / 295); rescreen-water 481 (296 / 185); creek-band rows 50 (45 / 5); large-river rows 14 (11 / 3); tier A 268; moderate 8,061; stringent 7,655; lenient 8,458 and every ADM0 count unchanged (all four rows are domestic).  `ba1_screens.csv` is now the edge screens' record: completeness 0 open; whole-graph attributability 803/803 (779 by the screens on their border arc, 24 non-touching rows by the corridor census).  `build_all` EXPECTED, the `apply_overlays` docstring and `tests/test_apply_overlays.py` updated; METHODS, PROVENANCE, REPRODUCING, FUTURE_WORK.  Record: `build_data/arc_and_combined_screens/` and `build_data/water_screen_rebuild/` (`border_arc.py`, `build_arc_cache.py`, `run_screens_ba1.py`, `ba1_screens.csv`, `ba1_report.txt`).

- **HydroRIVERS screens take the sampling rule of the other screens; three unnominated rows leave the water-only set (water-only 808 → 805 = 408 / 397; moderate 8,059 → 8,061; stringent 7,650 → 7,653).**  The three HydroRIVERS-family screens (domestic sweep, cross-border sweep — which also computes the cross-border HydroLAKES share — and creek-band enrichment) set the number of samples on each part of the shared border from its coordinate length — one per 4.5×10⁻³°, about 500 m along a north–south line but only about 500·cos(latitude) m along an east–west one — so how many points a border received depended on its latitude and orientation; the Natural Earth screens and the domestic HydroLAKES sweep already set it from the geodesic length (⌊L/500 m⌋ + 1 intervals, at least 2).  On the maintainer's decision (campaign `gs1`) all three now use that rule.  Both rules space the points evenly along each part in coordinates, so the average spacing is below 500 m while single intervals vary with direction and latitude (median 493 m, 5th–95th percentile 403–545 m on the shipped borders).  Re-run on the pinned inputs, the change reshuffles bar-edge cases in both directions (median coverage change about zero).  **Nineteen creek-band pairs were newly nominated** with no adjudication record (17 domestic, 2 cross-border) and went through the standard two-pass — blind GPT-5.6 Sol research, Sonnet-5 adversarial judgment, gate A 0 / B 1 / C 6 / D 12 — and the maintainer ruled the one disagreement (Vitebsk↔Zilupes novads) not water-only after a gap measurement: all 19 rejected.  **Three shipped rows were no longer nominated by any screen** (Lekoumou↔Niari 0.50 → 0.49; Kyegegwa↔Ssembabule 0.50 → 0.33 on a 0.65 km border; Hai Duong↔Quang Ninh 0.51 → 0.49 — creek-band rows ruled water-only on maps on 2026-09-14) and, on the maintainer's decision, leave the water-only set: the database is complete relative to its screens, and a row no screen nominates falls outside the method.  That is **not a finding that they are land**; the edges stay as ordinary land borders and the three are recorded as known omissions in `docs/FUTURE_WORK.md` §4.  Counts: water-only 805 = 408 with a fixed crossing / 397 without; river 691 (396 / 295); rescreen-water 483 (298 / 185); creek-band rows 51 (47 / 4); tier A 270; moderate 8,061; stringent 7,653; lenient 8,458 and every ADM0 count unchanged (all three are domestic).  Completeness 0 open; whole-graph attributability 805/805.  Also fixed in the working archive: the creek-band enrichment script, which a later comment edit had left unparseable.  Also corrected in METHODS: the HydroLAKES rung's nomination total counted two sweep rows that are not edges (293 → 291 on the edge list).  Record: `build_data/geodesic_sampling/`.

- **The source-relabel attributions re-adjudicated under the current two-vendor design; no data change (campaign `sr1`, 2026-09-20).**  Stage 1 reassigns eleven reviewed sliver-corridor strips of ten host polygons to the unit that administers the land before contiguity is measured, on the strength of an audit of 2026-07-04: a research pass and an adversarial refutation pass over the 14 strips the shape screen flags on cross-country borders, unanimous.  That audit predates the GPT-5.6 Sol research route (the first Codex handoff is 2026-07-10), its workflow script and output were not kept, and the session that ran it is long gone, so **no model was on record for either pass** — the one adjudicated input of the database without a model-labelled record.  The shape screen was re-run on the pinned GeoPackage (144 candidates, 14 touching a cross-country border across 13 hosts, identical to the frozen scan) and all 14 strips went through the standard pass, blind to the shipped treatment: a GPT-5.6 Sol research pass, then a Sonnet-5 adversarial judgment pass with no repository access.  **Both passes confirmed every attribution, owner codes included** — 11 strips to a same-country neighbour (Arusha's two ribbons to Mara and Kilimanjaro, Gedo to Lower Juba, Wajir to Garissa, Galgaduud to Mudug, Lamwo to Kitgum, Salta to Jujuy, ʿAsīr to Jizan, Atyrau to West Kazakhstan, Braničevo to Bor, Béchar to Tindouf) and 3 kept as the host's own territory (the Vennbahn treaty corridor, the Courantyne west-bank strip, the Dhekelia link corridor).  Gate K 12 / C 2 / B 0 / F 0; the two C rows are the judgment pass's requests for a human glance, closed by the maintainer the same day.  No flag, no manifest row and no count changes; METHODS, PROVENANCE, both drafts and the manuscript now name the models behind the attributions.  Record: `build_data/sliver_readjudication/`.

- **Way-class follow-up of the crossing pipeline: one fixed-crossing flag removed (water-only 808 = 409 / 399; moderate 8,060 → 8,059).**  Layer 1 of the four-layer `has_bridge` pipeline accepts any OpenStreetMap way tagged as a bridge on a road, path or railway; the rule that only a road or rail crossing counts is applied by the later layers, and a row on which the screen and the web verification agreed never reached the adversarial recheck, the one layer that states the footbridge exclusion.  The screen had kept way names, not classes, so a diagnostic re-query (campaign `wc1`, 2026-09-20; OpenStreetMap as of that date) recorded the class of every qualifying way for the 354 bridged rows with a layer-1 "bridge way found": 4,923 ways, 899 of them foot or cycle ways; **340 rows have a road or rail way in both units**, 6 have foot or cycle ways only, 5 a service road, farm track or access-restricted way only, 3 a disused railway or a bridge outline only.  Of those 14, 11 rest on a road or rail structure named by the web verification or an earlier recheck, or on a maintainer ruling (Puente Arce, the Pļaviņas dam-top road, the Rāmnieki bridge, the Grevelingendam, the H-03 bridge at Zhvanets, Portumna Bridge, the Saltinho bridge, the PY19 bridge, the Aghband–Kalaleh bridge, the Spiersbachbrücke, the Margara bridge).  The 3 with no such structure on record went to the GPT-5.6 Sol adversarial recheck: Sankt Gallen↔Gamprin was confirmed (the Haag–Bendern road bridge, 370 m from the farther unit) and two downgrades were proposed.  Maintainer rulings of 2026-09-20: **Basel-Landschaft↔Baden-Württemberg (`CHE004<->DEU001`) loses its flag** — its only crossing is the foot and cycle way over the Augst–Wyhlen barrage — and Telšiai↔Vaiņodes novads keeps its flag under a convention now stated in METHODS: a structurally complete railway bridge on a disused line with its track in place counts, because the line can reopen (the logic already applied to politically closed borders).  Counts: water-only 808 = **409** with a fixed crossing / **399** without (was 410 / 398), river rows 397 / 297, base file 104 / 194; ADM1 moderate **8,059** (was 8,060); lenient 8,458, stringent 7,650 and every ADM0 count unchanged.  Base CSV re-pinned (`b95d5f08…c986cff`, LF-normalised); a `wc1` clause on the three rechecked rows' provenance.  Record: `build_data/water_screen_rebuild/bridge_unification/` (`bridge_way_class_*`, `wc1_*`).

- **REPRODUCING: the OpenStreetMap bridge screen described as coded (docs only).**  The screens list said the bridge screen takes a "road/rail bridge, causeway, dam-top road, or tunnel … (ferries and footbridges excluded)".  The query is `way[highway][bridge]`, `way[railway][bridge]` and `man_made=bridge`, and the tag rule drops only ways under construction or proposed, so a bridge on a footpath or cycleway passes it; the rule that only road or rail crossings count is applied by the later layers (web verification, adversarial recheck, maintainer rulings).  Found while sizing how many bridged rows could rest on a foot-only way; a way-class diagnostic over the 354 bridged rows with a layer-1 "yes" was run the same day (`build_data/water_screen_rebuild/bridge_unification/bridge_way_class_*`; 340 have a road or rail way in both units, and the remaining 14 are being reconciled against their verification records).  No data change.

- **METHODS / PROVENANCE: two July statements made exact (docs only).**  (1) The HydroLAKES cross-check was summarised as "15 cross-border lake candidates, 3 rejected as mixed, 12 shipped", which mixes two candidate sets and does not add up.  The archived records give **19** candidates: the first sweep flagged 27 borders, 15 of them not yet water-only (11 accepted; 2 mixed, Migori↔Mara and Diffa↔Lac; 2 left as they were, both Lake Malawi contacts of the water-surface units, accepted by the later full-ladder audit), and the geodesic 500 m re-run nominated 4 more (the Dead Sea accepted; the Burundi–Rwanda inter-lake connector and two Norway–Sweden segments rejected as mixed); 12 shipped = 11 + 1.  (2) The discharge-scaled-ladder diagnostic said its 26 added non-water edges were adjudicated "22 from its audit queue, 4 on frozen verdicts"; the four (`SSD002<->UGA002`, `NAM001<->ZMB110`, `HUN008<->SVK002`, `AFG013<->TKM003`) were re-adjudicated under the two-model design on 2026-09-01 with every other earlier rejection, so none rests on a frozen verdict.  Found by re-deriving the papers' July figures from the archived campaign records (`build_data/_archive_pre_rebuild/premeasure/flags_adjudication.json`, `build_data/geodesic_rescreen/REPORT.md`, `build_data/water_screen_rebuild/rejection_unification/rj{1,2}_rulings.json`); every other July figure checked was confirmed.  No data change.

- **One corridor-census nomination had no two-model record; re-adjudicated, rejection upheld (no data change).**  A code-level audit of the papers found that Vorarlberg↔Vaduz (`AUT008<->LIE011`; gap 492 m, short-corridor hit) — one of the 245 nominations of the 2026-09-10 corridor census — carried only a near-miss-era verdict and the *mechanical* closure of 2026-09-01 ("no current screen nominates this pair"), a premise that stopped holding when the re-derived census nominated it nine days later.  It was never queued for the census campaigns because it sat in the predecessor's file and was counted as already adjudicated, and the completeness check had hidden it by counting the mechanical closure as a record (it no longer does).  Campaign `nt4`, 2026-09-20, standard cross-vendor two-pass, blind: GPT-5.6 Sol research and Sonnet-5 adversarial judgment both returned not water-only at high confidence (the units are not adjacent; the gap is dry alpine ridge), so no maintainer ruling was needed.  METHODS now states the re-adjudication of the 201 earlier rejections exactly (199 on 2026-09-01; Cahul↔Vaslui on 2026-07-22; this pair on 2026-09-20) and carries a campaign paragraph.  Completeness: 0 open in every band.  Record: `build_data/water_screen_rebuild/corridor_census_v2/` (`nt4_*`).

- **METHODS: three stale passages corrected (docs only).**  (1) §2.4 and §4 still listed *five* genuine sub-tolerance borders, with the placeholder–Malawi lake corner shipping as a land-gap row; it was reversed on 2026-07-18 as a point contact, the shipped manifest has **four** rows, and the band therefore holds four genuine borders and three artifacts.  (2) The mid-lake paragraph of §8 said the rescreen-water manifest carries "the twelve HydroLAKES-nominated" lake reclassifications and the rescreen-gap overlay "the one" non-touching lake restoration; the shipped files carry **51** lake-class rows and **three** non-touching lake borders (Skadar, Tonlé Sap, Lac de Biaufond).  (3) The corridor-census description now states the rule as implemented: the 0.80 test is over *samples* and is the lake share plus the river share (a capped sum, a generous stand-in for a union); the wide variant nominates on lakes at 1,500 m plus big reaches at 2,500 m; the population is a planar 0.9° pre-filter followed by a geodesic gap of at most 100.2 km, existing edges excluded; and the bar-sensitivity statement covers all 24 shipped recoveries (re-checked 2026-09-20).  Found by auditing the manuscript's database section statement by statement against the code and the data.  No data change.

- **METHODS §2.5 (units policy) brought in line with the current screens (docs only).**  The section still said "the river-centerline screen uses a ~2.5 km degree approximation"; that was the June base run.  Every current screen — the Natural Earth river and lake ladders as well as the HydroRIVERS / HydroLAKES buffers — measures geodesic distance (`GEOD.inv`).  The list of surviving degree constants now also names the water screens' border-arc tolerances (5×10⁻⁴° to 2×10⁻²°), with the measured fact that they decide the arc for six edges only: 8,415 of the 8,434 edges outside the corridor census share an exact line.  No data change.

- **METHODS: the population of the edge screens stated exactly (docs only).**  "Screens run over every edge" means every edge that has a shared border arc to sample, **8,421** of the 8,458: the 13 de-facto overlay edges meet only across a disputed tract and have no arc in the standard layer (none is water-only), and the 24 rescreen-gap pairs belong to the corridor census.  Nomination and acceptance counts are unaffected.

- **PROVENANCE: verification-tier counts brought up to date (docs only).**  The "Verification tiers" section still gave the tier split as 201 / 238 / 297; the shipped `verification_tier` column reads **273 / 238 / 297** (tier A grew with the rows accepted by maintainer map ruling in 2026-09: 15 domestic large-river, 2 corridor-census, 54 creek-band and 1 pilot row).  The tier-A definition now names those groups.  METHODS and REPRODUCING already carried 273.  No data change.

- **PROVENANCE: HydroRIVERS and HydroLAKES added to the pinned-sources list (docs only).**  The list named the World Bank boundaries, the bridge classification and Natural Earth, and said inland water was "sourced from Natural Earth", although the HydroRIVERS and HydroLAKES rungs of the water-screen rebuild nominate a large part of the water-only set.  The new entry states their role (screening inputs only: they nominate, audits decide; no HydroSHEDS file is redistributed or checksum-pinned, because the database is rebuilt from the reviewed manifests and the pinned GeoPackages) and gives the two dataset citations (Lehner & Grill 2013; Messager et al. 2016).  No data change.

- **HydroLAKES bar lowered from 0.5 to 0.40, the Natural Earth lake bar; the newly nominated band adjudicated (no data change).**  The two lake rungs had carried different bars for no recorded reason: the NE lake bar of 0.40 has a derivation (bimodal coverage, bar in the empty valley just under the weakest genuine NE-captured lake border at 0.48; `build_data/lake_screen_analysis/lake_ladders.py`), while the HydroLAKES bar had only been lowered from 0.6 to 0.5 in July to match the river bars.  The band [0.40, 0.50) holds 55 edges: 14 ship water-only, every one also nominated by a river rung; 20 had been rejected by earlier audits; **21 were new** and were adjudicated by the standard cross-vendor two-pass (GPT-5.6 Sol research: 20 not water-only / 1 water-only; Sonnet-5 adversarial judgment: 21 not water-only) with a maintainer map ruling on the one disagreement (St. Paul↔St. Peter, Antigua — not water-only).  **All 21 rejected: no flag and no count changes.**  METHODS (rebuild parameters; a campaign paragraph), PROVENANCE and REPRODUCING now give the HydroLAKES bar as 0.40.  Record: `build_data/water_screen_rebuild/hydrolakes_band/`.

- **METHODS / PROVENANCE: post-#122 review pass (docs only).**  Two current-state figures had gone stale.  (1) The creek-band rows' crossing split is **48 / 6**, not 47 / 7: the 2026-09-14 campaign shipped 47 / 7 and the crossing unification of 2026-09-16 then located a bridge on Haiphong↔Quang Ninh (Cầu Lại Xuân); the METHODS S4 row and the PROVENANCE manifest table now give both (the campaign paragraphs keep the 47 / 7 they reported).  (2) "34 of the 623 shipped river borders the two hydro sweeps cover" dated from 2026-09-10; live, **673** river rows sit on existing borders (694 river − 21 non-touching) and 34 of them (10 base + 24 rescreen-water) fall below the 0.50 bar at 500 m — the 34 is unchanged because every row added since clears the bar by construction.  No data change.

- **The ten arbitrated verdicts are now maintainer map rulings; the third model no longer stands behind any row (no count changes).**  Ten verdicts of the 2026-07 audit — the pre-2021 Latvia/Lithuania subdivision-vintage pairs and the two lake-surface placeholder contacts — had been delegated by the maintainer, for want of map evidence, to a Fable-5 final-arbitration pass (2026-07-17; nine shipped, one rejected; one inter-run disagreement settled by a re-measurement tie-break).  They were the only verdicts in the database resting on that model.  Campaign `ar1` (2026-09-19): a worksheet on the shipped WB geometry — the existing GPT-5.6 Sol research and Sonnet-5 judgment verdicts (both water-only on all ten), a deterministic overlay of OSM waterways along each arc (50 m sampling; share within 100/250/500 m of a river or stream, longest dry run and its position), the HydroRIVERS/HydroLAKES instrument, and a rendered map per pair — and the maintainer's ruling on each: **all ten match the arbitration** (Telšiai↔Saldus not water-only; nine water-only).  No flag, count or file other than `rescreen_water_overlay_pairs.csv` changes: the nine rows' `source` now cites the maintainer ruling in place of the arbitration clause, and the 2026-09-18 pilot row's `source` no longer names the pilot's two models, so no shipped provenance string names a retired model; tier A is now literally human-verified for the nine.  The adjudication design is two models, one per vendor, plus maintainer map rulings.  METHODS (escalation paragraph; §8 paragraph), PROVENANCE updated.  Both files now also name the two standing adjudication models — OpenAI's GPT-5.6 Sol, run in the Codex app (research pass and crossing recheck), and Anthropic's Claude Sonnet 5 (adversarial judgment) — matching the papers.  **Terminology:** the per-row provenance had paired a product name with a model name (`Codex research + Sonnet-5 adversarial judgment`); both passes are now labelled by their model — `Codex research` → `GPT-5.6 Sol research` (608 occurrences) and `Codex adversarial recheck` → `GPT-5.6 Sol adversarial recheck` (131) in `rescreen_water_overlay_pairs.csv`, `rescreen_gap_overlay_pairs.csv` and `build_data/bridge_classified_authoritative.csv` (text of `source`/`note` only; the base CSV's SHA-256 re-pinned, LF-normalised `a14cd879…0c7ac9b`, in `build_all.py`, PROVENANCE, REPRODUCING), and the same relabelling in METHODS, PROVENANCE, FUTURE_WORK, the bridge methodology note and this file.

- **Pilot re-adjudicated under the cross-vendor design: one existing border reclassified water-only (807 → 808; stringent 7,650; moderate unchanged).**  The nine-pair pilot of the 2026-07 audit queue had been adjudicated by the original audit design — a Sonnet-5 research pass feeding a Fable-5 judgment pass, both on one vendor — before the research pass moved to GPT-5.6 Sol, and was never re-run; all nine were rejected and none shipped, but the statement that every verdict on record carries the cross-vendor design did not hold for them, and `completeness_check.py` hid it by counting membership of `audit_queue.csv` (which lists the pilot) as a cross-vendor record.  Campaign `pr1` (2026-09-18): all nine still nominated by a current screen → GPT-5.6 Sol research, blind (9/9 valid; 8 not water-only, 1 water-only) → Sonnet-5 adversarial judgment (9 agents, one structured return each) → gate A 0 / B 2 / C 4 / D 3 → deterministic gap measurement → maintainer map rulings on the two disagreements: **Kapisa↔Parwan accepted** along the Panjshir River (longest uncovered run 1.0 km of 97 km), Kuçovë↔Lushnjë upheld as land; eight rejections stand.  The accepted pair passed the four-layer bridge pipeline without a recheck (unified OSM screen: 7 open bridge ways in both units; research and judge agree; trunk-road bridge on the shared arc) and ships as a tier-A row of `rescreen_water_overlay_pairs.csv` (485 → 486).  Counts: water-only ADM1 807 → **808** (409/398 → **410/398**), river 693 → 694, tier A 272 → 273, stringent 7,651 → **7,650**; edges 8,458, moderate 8,060 and ADM0 326/320/300 unchanged; attributability 808/808, completeness 0 open.  `build_all.py` EXPECTED and `tests/test_apply_overlays.py` moved; METHODS (§8 paragraph), PROVENANCE, REPRODUCING updated.  The completeness check now excludes the pilot from the audit-queue record and counts it only through the frozen `pr1` rulings.

- **Overlay engine: canonical row order; the committed edge list and water table re-sorted once (moves only, no row or count changes).**  A clean `--full` rebuild had reproduced the shipped edge list and water table row for row but not in the committed order: the engine appended overlay rows at the end (`append-only`), so the committed files carried the order of the project's append history (drift from edge 8,431 and water row 299 onwards, surfaced by the bu1 rebuild check). `scripts/apply_overlays.py` now writes both files in canonical order — native/base rows in build order, verbatim, then the overlay rows in registry order and manifest row order — the order a fresh rebuild produces; running it once re-sorted the committed files (6 edge lines and 53 water lines moved; both files set-identical to before). Verified: `--check` byte-stable no-op, `build_all.py` counts unchanged (8,458 / 8,060 / 7,651; water 807 = 409/398), and a clean `--full` rebuild from the pinned GeoPackages now reproduces `pericoupled_adm1_edge_list.csv`, `water_separated_pairs.csv` and `PeriTelecoupling_clean.csv` byte for byte. `REPRODUCING.md` byte-identity caveat updated accordingly.

- **Crossing flags unified: the four-layer fixed-crossing pipeline re-run over all 807 water-only rows; 14 flags changed on maintainer rulings (bridged 403 → 409, unbridged 404 → 398; moderate 8,054 → 8,060; campaign bu1, 2026-09-16).**  Water-only status had been unified (ru1/wu1/wu2) but the crossing flags came from three generations — the June base pipeline (OSM classifier, ~130 m unit buffer + 400 m sweep; 57 huge-lake rows never queried), the rebuild-era four-layer runs (a faithful July copy; a 50 m/300 m September fork; location tolerances ~3 km / 1.7 km / 500 m), and the folded pre-rebuild rows with no screen or location record (45 rescreen-water, 6 rescreen-gap, 3 shore contacts).  Layer 1 (`bu1_screen.py`: the shipped classifier's query and tag rules, 130 m in-both-units test, corridor stand-in for non-touching pairs, dense 500 m sweep on borders wider than 0.5 deg²) answered 807/807: agree 691, no bridge way for 54 bridged rows, a bridge way for 56 unbridged rows, tunnel/dam-top only for 6.  Those 116 + 15 bridged rows without a location record → GPT-5.6 Sol adversarial recheck (88 yes / 43 no; structure + coordinates + open-to-traffic + in-both-units) → location test (≤ 500 m of the shared arc or ≤ 750 m of both units; 750 m–3 km flagged; 2 wrong-unit citations caught: Yacyretá, Queen Louise) → 27 proposed flips → maintainer map rulings (verbatim `bu1_maintainer_rulings_2026-09-16.txt`): 10 of 20 upgrades and 4 of 7 downgrades accepted, 13 flags kept.  Data: `rescreen_water_overlay_pairs.csv` 8 flags + a `bu1` provenance clause on every row's `source` (also on all 24 `rescreen_gap` rows); `bridge_classified_authoritative.csv` 6 flags + a `bu1` clause on every `note`, SHA-256 re-pinned (`00e4447a…8f6b769`, LF-normalised) in `build_all.py`, `PROVENANCE.md`, `REPRODUCING.md`; `water_separated_pairs.csv` base flags synced; `apply_overlays.py` byte-stable; `build_all.py` EXPECTED moved; a full `--full` rebuild from the pinned GeoPackages reproduces the shipped edge list and water table row for row (set-identical, 8,458 edges and 807 water rows; only the order of the appended overlay rows differs from the committed files, a pre-existing drift of the append history that is not part of this change); ADM0 roll-ups unchanged (26, 20/6).  Docs: METHODS `has_bridge` paragraph now states the four layers and their rules as one process for all rows; §8 campaign paragraph.  Record: `build_data/water_screen_rebuild/bridge_unification/`.

- **Domestic creek band adjudicated: 54 existing borders reclassified water-only (water-only 753 → 807; moderate 8,061 → 8,054; stringent 7,705 → 7,651; campaign dc1, 2026-09-14).**  The rebuilt HydroRIVERS screen's creek band (≥ 0.5 of a border within geodesic 500 m of any reach, < 0.5 at ≥ 10 m³/s) had been audited cross-border and wherever another rung co-nominated the edge; its 714 domestic creek-only edges had been set aside on 2026-07-10 as document-only. That gate is withdrawn (thresholds nominate, audits decide): the band went through the standard cross-vendor two-pass (GPT-5.6 Sol research → Sonnet-5 adversarial judgment, no repository access, 716 tool uses for 715 agents = the structured returns) together with the one edge restored on 2026-07-19 after the screen populations froze and therefore never screened (Balzers↔Planken, creek-band itself) — 715 edges; research water-only 65, judge 55; gate A 30 / B 60 / C 175 / D 450. Because the judges mostly derived their dry component from the complement of the HydroRIVERS share, a deterministic gap measurement (`measure_dc1.csv`: km of border > 500 m from any reach, longest contiguous run at 500/1,000 m, position on the arc) accompanied the 90 A/B pairs to the maintainer, whose map rulings (verbatim, `dc1_maintainer_rulings_2026-09-14.txt`) accepted 54 (20 dual-true, 21 research-only, 13 judge-only) and upheld 36 as land. Every accepted row passed the four-layer bridge pipeline (OSM Overpass screen with the in-both-units polygon test → agent verification → GPT-5.6 Sol adversarial recheck of the 35 disagreements/unknowns → coordinate cross-check against the shared WB arc): 47 bridged / 7 not. Rows appended to `rescreen_water_overlay_pairs.csv` (431 → 485), `verification_tier` A, `adjudication` cross-vendor (A 272 / B 238 / C 297); `apply_overlays.py` byte-stable; `build_all.py` EXPECTED and the manifest-count test moved; whole-graph attributability 807/807 (`attributability_check.py` now reads the campaign's screen record); the forward completeness check reports zero open nominations in every band. Record: `build_data/water_screen_rebuild/domestic_creek/`.

- **Corridor census presence-rule residue adjudicated; the post-hoc transect-support floor withdrawn (campaign nt3, 2026-09-11; docs only, data unchanged).**  The rebuilt corridor census's 80 new nominations split 8 by the 0.80 share rule, 30 only under the wide ladder and 42 by the short-gap presence rule; the nt2 extract had set aside the 33 presence-rule nominations below a 0.25 transect-support floor chosen after the fact. The floor is withdrawn (thresholds nominate, audits decide) and the 33 went through the standard cross-vendor two-pass (GPT-5.6 Sol research → Sonnet adversarial judgment, blind to priors → gate): all 33 rejected on convergent verdicts — 15 sea-separated harbours and straits (Grand Harbour, Marsamxett, the Bay of Kotor, Al Hoceima Bay, the Straits of Johor, the Kanmon Strait, the Caicos channel), 18 dry gaps with a third unit's land between (Maltese councils, Empty Quarter wadis, the Pešter plateau, Isle of Man parishes, Liechtenstein communes); gate A 0 / B 0 / C 3 / D 30, maintainer glance on C1–C3 with no override. Every corridor-census nomination is now adjudicated (79 of 80; the 80th is the already-ruled placeholder–Malawi point contact). METHODS §8 now also states the census's population and reach (with the lake-surface coverage check) and which thresholds are anchored versus inherited, with the bar sensitivity. Counts unchanged (edges 8,458; water 753 = 356/397; moderate 8,061; stringent 7,705; ADM0 326/320/300, roll-ups 26). Record: `build_data/water_screen_rebuild/corridor_census_v2/` (`nt3_*`).

- **Corridor census v2 and the nt2 recovery campaign: two non-touching water borders added (8,456 → 8,458 edges; water-only 751 → 753).**  The non-touching recovery census was re-derived (`build_data/water_screen_rebuild/corridor_census_v2/`): HydroLAKES (≥ 0.25 km²) joins NE lakes in the lake mask; lake polygons tested on a geodesic 125–1,500 m ladder; the HydroRIVERS test is a geodesic sample-to-reach distance (500 m; 1,000/2,500 m for reaches ≥ 1,000 m³/s) instead of the 2026-07 run's planar-degree buffer; the corridor is a set of transects across the facing frontage rather than one nearest-approach segment; third-unit and wedge flags recorded.  Diagnostic run over all 20,653 non-touching pairs within 100 km: all 22 shipped rescreen-gap rows re-nominated; 165 of the frozen census's 222 nominations re-found (the 57 lost are all adjudicated rejections); 46 new candidates (tier A share-rule 7 after excluding MOZXXX↔MWI003, tier B wide-ladder 30, tier C presence-rule with ≥ 0.25 transect support 9; 33 presence-only nominations below that floor dropped as noise).  Adjudication (nt2, 2026-09-10): GPT-5.6 Sol research → Sonnet-5 adversarial judge (blind to priors) → gate A 2 / B 4 / C 9 / D 31 → maintainer map rulings: **2 accepted** — Équateur↔Cuvette (COD/COG) across the Congo (dual-AI adjacent; only the 2,500 m big-reach rung nominates it) and Entre Ríos↔Artigas (ARG/URY) across Salto Grande (research adjacent on the Yacuy/Mocoretá limits; the judge's diagonal refutation rested on the third-unit statistic, which also fires on genuine shipped borders; maintainer: a short reach exists) — 44 rejected incl. Kandal↔Đồng Tháp (four-point corner touch), two Maltese harbour pairs (sea-separated) and Kaliro↔Serere (Pallisa separates).  Bridge pipeline: no structure in either corridor; both unbridged.  Counts: rescreen-gap 22 → **24** (6/18); edges 8,456 → **8,458** (cross-border 1,794 → 1,796); water 751 (356/395) → **753 (356/397)** = 639 river (344/295) + 114 lake (12/102); tiers A 216 → **218** / B 238 / C 297; attributability **753/753** with the v2 census recognised as the recorded corridor screen. Unchanged: moderate 8,061, stringent 7,705, regions 3,374, ADM0 326/320/300 and its 26 roll-ups (both country pairs carry land ADM1 crossings), rescreen-water 431, base 298, registry 3.  Method notes: the short-gap presence rule needs a transect-support floor when applied to transect sets; the 2026-07 census's river buffer was planar-degree, not geodesic as the docs said — corrected.

- **Pre-rebuild discovery nets retired as nomination steps (maintainer decision 2026-09-09; docs only, data unchanged).**  The ~1 km cross-border near-miss net and the 1–100 km lake band, the 5 km/10 km widening re-screens, the 2026-07-02/04 HydroRIVERS/HydroLAKES full-database cross-checks and, for the base classification, the original ~60%-within-2.5 km river screen are no longer presented as nomination mechanisms.  Proof: `build_data/water_screen_rebuild/hydro_fold/attributability_check.py` re-run on the shipped data — every one of the 751 water rows is nominated by the rebuilt screens alone (NE rungs ∪ HydroRIVERS/HydroLAKES domestic and cross-border rungs ∪ union-mask corridor census): base 298/298 by the NE rungs, widening 15/15, hydro-water 18/18, hydro-lakes 12/12, near-miss/lake-band rescreen-gap rows 6/6, domestic large-river 15/15, shore contacts 3/3.  The 51 folded rows keep their discovery provenance in `source`; the nets' audit records (the 48-pair near-miss funnel, the 10 km double-verification, the NE omissions that motivated the hydro rungs) remain validation evidence.  METHODS (overview, ledger rows, §8) and PROVENANCE reframed to one nomination story; two stale items fixed on the way — METHODS still said "4 of them retyped to river" (PR #108 missed this phrasing) and PROVENANCE's dataset table listed `rescreen_gap` as 16 rows (22 since 2026-07-23).  Counts, SHA pins and tiers unchanged.

- **Retype reversal: the four wu1 `lake → river` retypes (Itaipu, Kossou ×2, Volta) reversed by maintainer decision (2026-09-04); the per-arc "drowned channel" rule withdrawn.**  `water_type` returns to its original meaning — the Natural Earth layer that nominated the row — and the four rows carry their pre-ruling body names again (Represa Itaipu, Lac de Kossou, Lake Volta; Lagoa Mirim's body text likewise restored).  Descriptive only: `water_only`, `has_bridge`, tiers and every count are unchanged (edges 8,456; water 751 = 356/395; moderate 8,061; stringent 7,705; ADM0 326/320/300, roll-ups 26); the type split moves 641 river / 110 lake → **637 river / 114 lake**, the base classification 242/56 → **238 river / 60 lake** (298 rows).  Rationale: no package code reads `water_type`, and the retype forced a screened-vs-shipped reconciliation into every ledger table; the label now simply says which screen nominated the row.  Base bridge CSV SHA re-pinned (`build_all.py`, `PROVENANCE.md`); the dated 2026-07-25 entry below is left as written.

- **Rejection unification (rj1 + rj2) and Standard M: every verdict on record now carries the cross-vendor design; a never-queued domestic nomination band closed (+15 water-only rows).**  Maintainer decisions 2026-08-31 / 2026-09-01.  **rj1** re-adjudicated the 48 rejected candidates in the cross-border hydrography screen record whose only adjudication was a pre-rebuild design (two-stage ground truth / two-pass adversarial): GPT-5.6 Sol research (blind) → Sonnet-5 adversarial judge → deterministic measurement → maintainer gate; **all 48 upheld**, six by map ruling.  At that gate the maintainer ruled the water-only **acceptance standard is materiality (Standard M)**: a named surveyed line, ridge stretch, portage or overland connector defeats `water_only` regardless of its share of the arc, and the "~20%" figure in the adjudication prompts is an AI-pass screening tolerance only — the standard every prior maintainer ruling had already applied (`BRA025`↔`URY014`, not water-only at 10.2% dry) and one no shipped row contradicts (zero accepted verdicts quantify a 4–25% dry share); recorded in `docs/METHODS_adjacency.md` §8 (#105), `WATER_UNIFICATION_SPEC.md`, and the process docs.  **rj2** then swept the other screen records: 80 NE-rung frozen verdicts + 73 non-touching census rejections resting on the earlier designs (**all 153 upheld**; 2 closed mechanically below the census corridor bar) — so no verdict on record, shipped or rejected, rests on the pre-rebuild designs alone — **and 37 domestic large-river nominations (HydroRIVERS ≥ 0.5 in the ≥ 100 m³/s band) for which the 2026-07-10 queue registry had no domestic source — its medium-band source stopped at 100 m³/s, and large rivers were assumed covered by the Natural Earth rungs, which miss exactly these**, a genuine hole in the "every nomination adjudicated" claim.  Same pipeline (the judge required to name any dry component; 188 agents, zero repository reads); 32 dual-true items map-reviewed by the maintainer: **15 domestic river borders accepted** (Vjosa ×2, Nyong, Loange, Casanare/Meta, Lofa ×2, Saint John, Gauja, Tamesí–Pánuco, lower Imo, Mantaro, Katonga, Santa Lucía, Cầu, Đồng Nai), 17 declined — incl. three non-touching Yes rulings reversed on WB structure (Fălești↔Botoșani a Prut four-corner; Niassa↔Central/Northern Region mediated by the `MOZXXX`/`MWI004` lake-surface placeholders).  Crossings via the four-layer bridge pipeline (OSM Overpass screen, agent verification, adversarial recheck of 6, geocode + province-polygon cross-check — the Santa Lucía bridges fail the in-both-units test at 1.7 km from `URY016`): **11 bridged / 4 not**.  Rows appended to `rescreen_water_overlay_pairs.csv` (416 → **431**; tier A 193 / B 238 — the validation-study frame untouched).  Counts: water-only **736 (345/391) → 751 (356/395)** = 641 river (344/297) + 110 lake (12/98); moderate **8,065 → 8,061**; stringent **7,720 → 7,705**; tiers A 201 → **216** / B 238 / C 297; edges 8,456, ADM0 326/320/300 + 26 roll-ups, regions 3,374, base CSV 298, registry 3 unchanged.  Engine byte-stable no-op; `build_all` 12/12.  `docs/FUTURE_EDGE_AUDITS.md` gains #15 (Saramacca↔Sipaliwini: maintainer map review reads a point contact; WB arc stable 2.7 km; DECISION pending, no removal).  Campaign record: `build_data/water_screen_rebuild/rejection_unification/`.

- **Hydro-manifest consolidation: the cross-border extension of the rebuilt hydro rungs, then `hydro_water` + `hydro_lakes` folded into `rescreen_water` (registry 5 → 3; zero verdict change, zero count change).**  Maintainer decision 2026-07-28 (Option A: one whole-graph screen story).  **Step 1 — the extension (evidence, no data change):** the rebuild's HydroRIVERS/HydroLAKES rungs had run over *domestic* borders only, cross-border hydro coverage being inherited from the 2026-07-02/06 full-database sweeps; the same instrument (shared-arc sampling, geodesic 500 m) was run over all **1,794** cross-border edges → `crossborder_hydro_disposition.csv` (358 already-shipped / 292 frozen-verdict / 1,122 not-nominated / 20 non-touching / **2 NEW-candidates** gated to the maintainer, not shipped).  **All 14 previously-unrecorded shipped rows re-nominate** (river 0.776–1.000, lake 0.709 — and the seven ru1 demotions re-measured within ~0.003 of ru1's instrument, an independent cross-validation), and **whole-graph attributability holds: 736/736** shipped water rows are attributable to a recorded deterministic screen (NE rungs ∪ hydro domestic ∪ hydro cross-border ∪ recovery census).  **Step 2 — the fold:** the 18 `hydro_water` + 12 `hydro_lakes` rows moved into `rescreen_water` (386 → **416**) with their two-stage-ground-truth + 100%-human-map-verification provenance retained additively in `source` (`water_type` from the retiring registry constants; `border_km` dropped — the arc lives in the edge list); both manifests deleted; registry **5 → 3** (land_gap, rescreen_gap, rescreen_water).  The 30 water-CSV `note` values were canonicalized to the rescreen-water registry note after a value-neutral proof (all 30 agreed with their manifest on `has_bridge`/`water_type`/`water_body`) — the lg1 note-match trap handled head-on, not tripped.  Counts **unchanged**: edges 8,456; water 736 (345/391); moderate 8,065; stringent 7,720; ADM0 326/320/300, 26 roll-ups; base CSV 298 (SHA pin untouched); tier B 238; `adjudication` uniformly cross-vendor.  Engine byte-stable no-op immediately after the fold; `build_all` 12/12.  The hydro sweeps' discovery history stays in PROVENANCE as frozen validation record — the fold moves rows, not history.  Campaign record: `build_data/water_screen_rebuild/hydro_fold/`.

- **Water-screen unification (wu1): the last 94 water-only rows re-adjudicated under the standard cross-vendor process — one adjudication process now covers all 736 shipped rows; 3 mid-lake point/corner contacts removed by maintainer map ruling; 4 dam impoundments retyped lake → river.**  ru1 (2026-07-21) unified the river class; **94 rows had still never been through the cross-vendor two-pass**: the **63 base lake rows** (classified on the Natural Earth lakes layer alone — an instrument measured **below its own 0.40 bar on 97 of 139 HydroLAKES-positive queue rows, 70%**; 57 of the 63 carried `note=huge-lake/knowledge`, i.e. no screen ever nominated them), the **18 `hydro_water`** and **12 `hydro_lakes`** rows (two-stage ground truth + human map verification), and the Skadar `rescreen_gap` row.  All 94 were re-run blind — 92 through the research pass, 2 placeholder↔placeholder pairs routed straight to the maintainer.  **The measurement instrument had to change**: ru1's `frac_500 >= 0.80 ⇒ uphold` rule is **non-discriminating for lakes** (a genuine mid-lake border and a corner artifact both score 1.00), so lake-class contests were measured on the **arc-tolerance ladder** (arc length + component count at 1e-3 / 5e-3 / 2e-2) and treated as **advisory**, with the maintainer's map ruling deciding; the `>= 0.80` rule stayed decisive only for the 18 river-class `hydro_water` rows.  **Maintainer rulings.** *Not adjacent → removed* (3): Kasba Lake `CAN003`↔`CAN006` (four-corners point), Lake Edward `COD009`↔`UGA102` (point contact), Lake Victoria `TZA016`↔`UGA040` (diagonal non-adjacency; the neighbouring `TZA016`↔`UGA088` was upheld as genuine).  **These are the project's first removals against a *stable* WB arc** — 0.563 / 1.081 / 14.019 km at 1e-3, one component each, no collapse signature — so unlike the 2026-07-18 and 2026-07-22 precedents they rest solely on the maintainer's official-map check, which the evidence hierarchy permits as its top tier; recorded as such in `docs/FUTURE_EDGE_AUDITS.md` #11–#13.  Because these are **native S1 edges**, removal went into `_ADM1_FALSE_POSITIVE_DENYLIST` (2 → **5** pairs), not a manifest — an edge-list-only edit would have been undone by the next `--full` rebuild.  *Disputed areas → upheld with no political stance* (5): Bodensee ×2, Lake Nyasa ×2 and the Dead Sea were settled by the **WB+NE test** — WB holds a stable shared arc **and** NE/HydroLAKES say that arc is water, so water-only stands; the "undefined line" and sovereignty objections are legal questions neither dataset encodes.  *Type refinement* (5): the 2-value `water_type` is kept, and Itaipu, Kossou ×2 and Volta are **retyped `lake` → `river`** as dam impoundments of border rivers (reservoir named in `water_body`); Lagoa Mirim stays `lake`.  *Upheld* : the 8 river-class challenges the ladder measured at 0.887–0.985, and the 2 placeholder pairs.  **A rubric defect was found and corrected mid-campaign**: the research prompt inherited ru1's river wording ("the whole border follows ONE water feature"), and the research pass read that lead-in as a necessary condition, returning `water_only=false` for six borders it simultaneously described as entirely water (explicitly, for Ontario↔Michigan: "the one-feature test fails despite an all-water international alignment").  The judgment pass was given the corrected definition and overturned all six — the adversarial pass doing exactly what it exists for — and the generator is fixed at source.  **ru1 was re-checked, not assumed**: all 9 of its demotions measured 0.407–0.770, i.e. below the 0.80 bar, so each had independent deterministic support, and its auto-uphold rule is precisely the safeguard against the same ambiguity; ru1 stands, no re-run.  Counts: edges 8,459 → **8,456**; water-only 739 (345/394) → **736 (345/391)** = 626 river (333/293) + 110 lake (12/98); base classification 301 → **298** rows (242 river / 56 lake; SHA re-pinned in `build_all.py`, `PROVENANCE.md`, `REPRODUCING.md`).  **Unchanged**: moderate 8,065, stringent 7,720, regions 3,374, ADM0 326/320/300 and its 26 roll-ups, overlay registry 5.  `hydro_water` (18), `hydro_lakes` (12) and the Skadar row gained wu1 provenance **additively**, retaining their existing human-map-verification record rather than replacing it.  One item was routed out of scope rather than acted on: `BOL004`↔`PER007`, where WB's polygon named *Callao* (Lima's Pacific port) is a 4-part shape centred in the Puno altiplano whose contact with La Paz falls inside Lake Titicaca — an edge-existence/unit-identity question, registered as `docs/FUTURE_EDGE_AUDITS.md` #14 and shipped unchanged.  Engine byte-stable no-op; `build_all` 12/12.  Campaign record: `build_data/water_screen_rebuild/water_unification/`.

- **Lake-gap retirement (lg1): the last lake-gap row (Skadar) folded into rescreen-gap; the lake-gap overlay retired.**  The symmetric bookend to rg1. After the 2026-07-22 Peipus removal the lake-gap overlay carried a single row — Malësi e Madhe↔Bar across Lake Skadar (ALB022↔MNE002).  It was folded into `rescreen_gap_overlay_pairs.csv` (21 → **22** rows; now 19 river / 3 lake, 6 bridged / 16 not) with lg1 provenance; `lake_gap_overlay_pairs.csv` **deleted**; overlay registry **6 → 5**.  **No re-adjudication** (unlike rg1): Skadar's verdict is already top-tier — the two-pass adversarial adjudication of all 57 water-band candidates (1 genuine / 56 rejected) plus human map verification (2026-07-04) — and the rebuild's recovery census independently re-nominates it (frac_lake 0.98), so the fold is pure manifest consolidation, verdict unchanged.  The 1–100 km water-corridor band census is now a historical instrument with zero shipped manifests of its own (Peipus removed, Skadar folded); its 57-candidate record stays frozen as validation evidence.  Counts **unchanged**: edges 8,459; water-only 739 (345/394); moderate 8,065; stringent 7,720; ADM0 326/320/300, 26 roll-ups; regions 3,374.  Engine byte-stable no-op; `build_all` 12/12.  Campaign record: `build_data/water_screen_rebuild/lake_gap_fold/`.

- **Peipus removal + river-gap retirement (rg1): the old ~1 km near-miss net retired as a provenance vintage; two corner-contact artifacts removed by maintainer map ruling; the river-gap overlay folded into rescreen-gap.**  (1) **Jõgeva↔Pskov (EST006↔RUS061, Lake Peipus) removed 2026-07-22**: the original verdict's map source (Google) was withdrawn by the maintainer; the WB-internal signature shows a Tartu–Jõgeva–Pskov **corner contact** (nearest gap 0.0 m at a point shared with Tartu; taper profile, no shared segment) — `lake_gap` manifest 2 → **1** row (Skadar only).  (2) **rg1 re-adjudication of the river-gap overlay's 6 pairs** under the standard cross-vendor process (GPT-5.6 Sol web research, blind → Sonnet-5 adversarial judgment, 6/6): four dual-AI confirms (Tulcea↔Odesa, Caraș-Severin↔Borski, Saarland↔Grevenmacher, French Guiana↔Marowijne); **Galați↔Odesa KEPT by maintainer map ruling** — adjacent via **Insula Cailor**, ~0.5 km water frontage, arc corrected 0.02 → **0.5 km** — overruling a dual-AI not-adjacent verdict and the WB corner signature (706 m min gap at the Giurgiulești tripoint, 39 m from Cahul); **Cahul↔Vaslui (MDA006↔ROU041) DEMOTED by maintainer map ruling** — a Cahul/Cantemir–Vaslui/Galați **four-corner artifact** (judgment caught the research pass citing the Cahul–Oancea bridge, which is in Galați county; WB signature: contact point ON Galați, every Cahul boundary point near Romania closer to Galați than Vaslui, 677:0; the true frontages Cahul↔Galați 113 km and Cantemir↔Vaslui 74 km were always native edges).  (3) **Fold**: the 5 surviving rows moved into `rescreen_gap_overlay_pairs.csv` with rg1 provenance (16 → **21** rows); `river_gap_overlay_pairs.csv` DELETED; overlay registry 7 → **6** (the dead river_gap edge-style removed from the engine); the ~1 km near-miss net is retired — its 48-census record (incl. the 19 audited dry negatives) stays as frozen validation evidence, and the maintained cross-border census gains the two re-entered members (pre-adjudicated by these rulings).  Counts: edges 8,461 → **8,459**; water-only 741 → **739** (345/394); moderate **8,065** and stringent **7,720** unchanged (both removals lenient-only); ADM0 326/320/300, roll-ups 26 (20/6), regions 3,374 unchanged.  Engine byte-stable; `build_all` 12/12.  Campaign record (spec, frozen queue, research + judgment verdicts, WB signatures, rulings): `build_data/water_screen_rebuild/river_gap_fold/`.

- **River-screen unification (ru1): every pre-rebuild river-class water verdict re-adjudicated under the standard cross-vendor process; the wide-river and audit-water overlays folded into the rescreen manifest; 9 verdicts demoted to mixed land by maintainer map ruling.**  All 262 pre-rebuild river verdicts (the base classification's 246 river rows + the 13 wide-river + 3 audit-water overlay flags) were re-adjudicated **blind** under the standard process (GPT-5.6 Sol web research — validator content checks passed — → Sonnet-5 adversarial judgment, 262/262), the 38 contested verdicts measured deterministically (the IRN013 instrument: share of the exact WB border within geodesic 500 m / 2 km of HydroRIVERS/HydroLAKES), and the 16 pairs the measurement could not settle map-reviewed by the maintainer (2026-07-21).  Outcome: 216 clean dual-AI confirmations; 37 upholds (22 decisive at ≥0.80 water-share — incl. **Vratca↔Olt at 1.00**, vindicating its 2026-07-02 human adjudication against a judge-side challenge — 8 flagged agreements, 7 maintainer rulings); and **9 demotions to mixed land** (LAO002↔THA010 Mekong, HRV006↔HUN015 Drava, ARG009↔PRY016 Pilcomayo/Estero Patiño, CHE026↔DEU001 Rhine/Rafzerfeld, ARM007↔TUR045 Akhurian, LSO004↔ZAF002 Caledon, AFG001↔TJK001 Panj/Pamir, AGO005↔NAM005 Okavango, CMR003↔COG012 Dja–Sangha) — ordinary land edges now, pericoupled under every standard.  The **wide-river and audit-water overlays are retired**: their 15 surviving rows folded into `rescreen_water_overlay_pairs.csv` with ru1 provenance (371 → **386** rows), the overlay registry 9 → **7**; the base bridge CSV drops to **301** rows (SHA-256 re-pinned).  The NE river screen (2.5–20 km ladder) is now one uniformly adjudicated step.  Counts: water-only **750 → 741** (345/396); ADM1 moderate **8,063 → 8,065**, stringent **7,711 → 7,720**; ADM0 roll-ups **28 → 26** (the bridged AFG↔TJK and ARG↔PRY roll-ups dissolve), ADM0 stringent **298 → 300**; edges (8,461), regions (3,374), ADM0 326/320 unchanged.  Campaign record (spec, frozen queue, research + judgment verdicts, measurement, rulings): `build_data/water_screen_rebuild/river_unification/`.

- **Future-edge-audit register executed: two artifact edges removed, one GAUL-split unit merged, all placeholder units identified (`docs/FUTURE_EDGE_AUDITS.md`).**  All 10 queued items resolved (deterministic geometry passes + five research adjudications, 2026-07-18).  Maintainer decisions: **Grand Gedeh↔Rivercess removed** (a river-confluence quadripoint stretched into a 1.12 km cardinal-leg connector; OSM and GADM both show a point contact) and **Apure↔Amazonas removed** (Amazonas' territorial-division law names no Apure neighbour; the 2.35 km contact is a mid-river seam where Bolívar's east-bank sliver was dropped) — both added to `_ADM1_FALSE_POSITIVE_DENYLIST`; **RUS050 ("Name Unknown") merged into RUS024 Kalmykia** via the new reviewed `_ADM1_UNIT_MERGES` build step (the polygon is the republic's own Gorodovikovsky + Yashaltinsky salient, split and left unnamed upstream in FAO GAUL; its Rostov/Stavropol frontages fold into the existing Kalmykia rows); **MOZXXX↔MWI003 removed by reversing its land-gap recovery** (maintainer map ruling: the true contact is a point — the WB arc collapses to one coordinate under tight tolerance; `land_gap_overlay_pairs.csv` 5 → 4); and **three shore contacts of proven water-surface polygons maintainer-confirmed water-only** (KHM000↔KHM004, KHM000↔KHM006 — Tonlé Sap; ZWE011↔ZWE008 — Lake Kariba; lake, no fixed crossing; rescreen-water manifest 368 → 371).  Retained/validated: Osijek-Baranja↔Bács-Kiskun confirmed a genuine ~8 km border (dispute-contingent on the Croatia–Serbia tripoint-pocket attribution); the Seymareh water flag upheld by measurement (88.4% river at 500 m); KHM000 proven the Tonlé Sap water-surface polygon, ZWE011 Lake Kariba's, OMN009 Oman's Madha exclave, LCA001 Saint Lucia's crown-land tract.  Count effects: ADM1 edges **8,467 → 8,461**, regions **3,375 → 3,374**, water-only **747 → 750** (352/398), moderate **8,072 → 8,063**, stringent **7,720 → 7,711**; the ADM0 layer unchanged.

- **Batch b2 adjudication completed under the standard cross-vendor two-pass design (+49 water-only flags; b2 total 125; all six tranches uniform).**  The remaining b2 verdicts were adjudicated by the standard process — GPT-5.6 Sol web research over all 393 pairs (handoff validator: 0 content problems) → Sonnet 5 adversarial judgment — with a 69-row human map triage: **49 water-only flags shipped**, 40 maintainer-accepted and 9 resolved by a human-delegated **Fable 5 final arbitration** — seven of the eight pre-2021 Latvia/Lithuania vintage pairs arbitrated (adjudicated on the shipped WB geometry itself; the eighth, Telšiai↔Saldus, rejected) and the contacts of the two `Area under National Administration` polygons, identified from their WB adjacency signatures as the Malawian and Mozambican **Lake Malawi/Niassa water-surface units** (1954 median-line boundary, IBS No. 112); one arbiter-internal disagreement was settled by a deterministic re-measurement tie-break (frozen with the verdicts).  Every accepted pair passed the four-layer bridge pipeline (49 pairs: 32 bridged / 17 not; the province-polygon layer corrected one off-border citation — the Kerio crossing — to the on-reach Kolowa Rd–Rorok Rd bridge, WB polygon test PASS).  Count effects: water-only **698 → 747** (352/395), ADM1 moderate **8,089 → 8,072**, stringent **7,769 → 7,720**; ADM0 roll-ups **27 → 28** — MOZ↔TZA completes as all-water (bridged, so ADM0 moderate stays **320**; stringent 299 → **298**).  All frozen verdicts under `build_data/water_screen_rebuild/verdicts/`.

- **Preregistered validation study of the water-only classification (uncertainty quantification).**  Sampling plan and deterministic sampler committed before the draw (`docs/VALIDATION_SAMPLING_PLAN.md`, seed 20260713); 180 rows rated by the maintainer plus a 30-row blind second-rater subsample.  Results (`docs/VALIDATION_STUDY.md`): dual-AI-tier precision **98.7%** (1/76; exact 95% CI on the error rate [0.03%, 7.1%]), weighted false-omission among AI-adjudicated negatives **≈ 1.1%** (1/39 in the high-signal stratum, 0/39 rest), mechanism auto-reject **0/20**, inter-rater **κ = 0.867**.  Both discovered errors corrected via the manifest path: `NIC016↔NIC017` (Río San Juan↔Rivas) **demoted** — the departments share a land border south of Lago Cocibolca — and `ITA005↔ITA020` (Emilia-Romagna↔Veneto, the Po) **added** with the four-layer bridge protocol (SS16 Pontelagoscuro + A13 Occhiobello ⇒ bridged).  Net counts: water-only unchanged at **698**, bridge split 319/379 → **320/378**, ADM1 moderate 8,088 → **8,089**.  PROVENANCE now defines the three **verification tiers** (A human-verified / B dual-AI convergent / C reviewed base) with these measured error bounds, and frames the dataset as a **versioned, uncertainty-aware adjacency benchmark** with a documented correction path.  Side records: `MLT009↔MLT055` rater-flagged non-adjacent (future-edge-audit list); Latvia 2021 subdivision-vintage caveat documented.

### Fixed

- **Nineteen malformed BibTeX keys renamed after their first authors (`al_analysis_2023` → `wu_analysis_2023`, `lpezhoffman_operationalizing_2017` → `lopezhoffman_operationalizing_2017`); no title, author, year or DOI changes.**  Nine keys had taken "al" from "et al." for a surname, and ten had lost a letter the key generator did not write in ASCII: an accented one (López-Hoffman's `lpezhoffman`, García-Martín's `garcamartn`, Schröter's `schrter`, Vilá's `vil` and five more) or the ø of Søndergaard (`sndergaard`).  RAG reference lists print each paper's key (`key: …`), and run traces list each chunk's.  The nineteen now follow the pattern of the other 246 keys, the first author's surname in ASCII, the key's title word and the year: `wu_analysis_2023`, `laroche_assessing_2022`, `sun_china_2025`, `bruck_drivers_2023`, `burra_human_2021`, `liu_multiple_2015`, `roux_product_2023`, `hong_spatiotemporal_2022`, `kan_telecoupling_2024`, `ahumadamexia_drivers_2025`, `alcantaraplazola_quantification_2021`, `garciamartin_linking_2021`, `lopezhoffman_operationalizing_2017`, `martinezvalderrama_mediterranean_2021`, `morenofernandez_resilience_2021`, `navarrogambin_paving_2025`, `schroter_distant_2020`, `sondergaard_fragmented_2024` and `vila_south_2022`; none collides with another key.  The three maintainer scripts' file-name overrides and the tests use the new keys; earlier entries of this changelog keep the keys as they were.  The nineteen papers' chunks take the new keys and the other 401 bundled files keep theirs, so the chunk fingerprint changes (`20e02d3c…` → `a695a3f9…`).  `chunk_embeddings.manifest.json` takes the new fingerprint without re-encoding the vectors: chunk texts and order are unchanged, and the two rebuilds for #151 left the vectors bitwise identical across key changes.  The embeddings backend loads them, and the committed avocado run's query still returns its eight passages with the same scores.  Tests +1 in `TestBundledBibliographyText`: every key has the form surname_word_year and starts with its first author's surname; it fails on the bibliography as it was, naming the nineteen.  The suite is now 1,422 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).  Also: #150's three entries below now give the chunk counts of their keys under one-file-per-entry matching (176 and 207, which per-file matching made 223 and 216; 353 either way) and no longer quote the fingerprint as it was then.

- **Bibliography DOIs and author names checked across all 265 entries: seven DOIs added or repaired, five surname-only author lists completed.**  Every DOI was checked for its form, against the paper that bundles it (its text or source PDF) and against doi.org and Crossref, whose titles were compared with the entry's.  Six entries had no DOI, `al_assessing_2022`'s stopped at "10.1007/s13280-", and `al_product_2023`'s ended in a U+FFFF character, carried over from its PDF's text; `format_recommendations()` prints the field.  Each now has the DOI printed on its paper's first page or held in its bundled record, confirmed at doi.org and Crossref (`al_drivers_2023`, `al_human_2021`, `al_multiple_2015`, `friis_land_2017`, `al_assessing_2022`, `al_product_2023`), or found at Crossref by title and author (`garnero_river_2024`, registered under the article's Spanish title).  `strecker_kenya_2023` (ICON 28(1)) keeps no DOI: Crossref has none.  `xu_spatial_2025` keeps the DOI its paper prints, 10.13249/j.cnki.sgs.20231200, though doi.org has no record of it (checked 2026-10-10).  The other 256 DOIs are printed in their papers and registered at doi.org; the 252 that Crossref holds carry the entries' titles (one differing only by Crossref's markup), and the other four are registered with the Chinese agencies ISTIC (three) and CNKI (one).  Two years differ from Crossref's by two (`vil_south_2022`, `sndergaard_fragmented_2024`) because the articles appeared online two years before their issues, and the entries give the issue year.  `friis_land_2017`, `garnero_river_2024`, `strecker_kenya_2023`, `su_stormwater_2025` and `xu_spatial_2025` gave surnames only ("Xu and Song"); their bylines give the full names (Xu Jingya and Song Zhouying, checked against the Chinese).  No other field of any entry holds a control or unassigned character.  Keys are unchanged, all 420 bundled files keep their keys, and the chunk fingerprint and the embeddings are unchanged.  Tests: `test_author_fields_list_every_author` also requires a given name or initials for every author, and `test_dois_are_complete` (+1) requires every DOI to be complete and present but for `strecker_kenya_2023`; both fail on the bibliography as it was.  The suite is now 1,421 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **The nine bibliography entries whose author field was an abbreviated list ("Wu et al.") list every author.**  `al_analysis_2023`, `al_assessing_2022`, `al_china_2025`, `al_drivers_2023`, `al_human_2021`, `al_multiple_2015`, `al_product_2023`, `al_spatiotemporal_2022` and `al_telecoupling_2024` (their keys took "al" for a surname) gave only the first author and "et al.", and RAG citations and `recommend_papers()` showed that as the whole author list.  Their authors are now taken from the papers: the full texts or source PDFs, with the pinyin and Chinese names of the four Chinese-language papers cross-checked, and, for Burra et al. 2021, whose manuscript gives initials only, the publisher's Crossref record (D.D. Burra to K.A.G. Wyckhuys).  The first author of `al_spatiotemporal_2022` is Hong Dandan; "Dandan" is the given name.  The keys are unchanged.  In RAG matching, "et" and "al" gave every "X et al." file a 0.10 bonus against these entries, and five other papers' files matched one of them on their own: Kosai et al. 2022, Morovati et al. 2024 and Newman et al. 2022 matched `al_analysis_2023`, Yao et al. 2021 `al_assessing_2022`, and Buerkert et al. 2021 `al_human_2021`.  None does now.  The one-file-per-entry rule (#151) had already kept them off, so all 420 bundled files keep their keys, and the chunk fingerprint and the embeddings are unchanged.  Tests +1 in `TestBundledBibliographyText`; it fails on the bibliography as it was.  The suite is now 1,420 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **The three bibliography titles cut where their files' names were are complete.**  `al_analysis_2023`, `al_drivers_2023` and `friis_land_2017` repeated their bundled files' names, which are cut at about 100 characters ("… A case study of", "… of the Global So", "… telecoupling framewor"), and RAG citations and `recommend_papers()` showed them so.  They now have their published titles, read from the papers themselves: the English title of Wu et al. 2023 (Geographical Research 42(11), 3003–3019) and the full texts of Brueck et al. 2023 and Friis and Nielsen 2017 (Ecology and Society).  #150 held them back until each entry went to one file (#151); with the published titles all 420 bundled files keep their keys, so the chunk fingerprint and the embeddings are unchanged.  Tests +1 in `TestBundledBibliographyText`; it fails on the bibliography as it was.  The suite is now 1,419 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **Documentation: the full-text score comes from the RAG index in use, and the embeddings threshold is 0.60 (no behaviour change).**  `RAGEngine.retrieve()`'s docstring gave 0.3 as the default threshold for embeddings, where the code uses 0.60, and the comment above `_build_fulltext_scores()`'s `retrieve` call said it passes `None` to get that default, where it passes 0.001 (TF-IDF) or 0.0 (embeddings) on purpose.  `_score_paper()`, `recommend_papers()` and a comment described the full-text score as TF-IDF, which is only the fallback backend, and `_score_to_confidence()` named the embedding model BGE-small; it is BGE-base.

- **`scripts/check_oa_status.py` matches the Zheng and Sun PDF by its new name.**  The source PDF in the maintainer's library (`D:\Allpdf`) and its two extracted texts (`D:\Allpapers\_markdown`, `D:\Allpapers\_markdown_stripped`) are renamed `Zheng and Sun - 2023 - The short-range and remote analysis of virtual water trade in China`, like the bundled file (#151).  The corpus-rebuild tables (`tmp/oa_status_report.xlsx`, `tmp/strategy_b_decision.xlsx`) and its summary cache outside the repository follow, so `scripts/rebuild_rag_corpus.py` finds the renamed text, writes the record under the new name and reuses the cached summary and extraction rather than calling the model again.  The script's override takes the new name; `scripts/build_paper_metadata_table.py` and `scripts/verify_papers_vs_bib.py` keep the old one for the copies in `D:\Check` that they read.

- **Each BibTeX entry goes to one RAG paper: 20 bundled papers' passages no longer carry another paper's key, title, authors and year (unique paper keys 400 → 420).**  `RAGEngine.load()` matched each Markdown file of `Papers.zip` to its best BibTeX entry on its own, and nothing stopped two files from taking the same entry: 17 of the 265 entries went to two to five files each, 37 files in all, so the 420 files carried 400 keys.  The passages of the 20 files that were not the entry's paper carried that paper's key, title, authors and year, so a retrieved passage was cited as the wrong paper (Agusdinata et al. 2022, "Critical minerals for electric vehicles: a telecoupling review", as Liu et al. 2022, "Sustainable minerals extraction for electric vehicles: A pilot study of consumers’ perceptions of impacts"); a reference list citing two such papers showed one, `max_chunks_per_paper` counted them as one paper, and the full-text score of `recommend_papers` credited the entry with their passages.  `load()` now matches every file before chunking and gives each entry only to the file that matches it best (`_assign_db_matches`; on a tie, the file that sorts first); the other files get metadata from their filenames, as unmatched files already did.  In each of the 17 groups the file that keeps the entry is the entry's own paper (title-word overlap 0.57 to 1.0; 11 of them carry the entry's DOI).  None of the other 20 files is in the bibliography (no DOI found in them is, and no other entry's title-word overlap with them exceeds 0.56), and only one of them has another entry above the 0.3 cut-off (Vina and Liu 2023, 0.322 with `chai_telecoupled_2024`, whose own paper is bundled), so they are not matched further.  The 420 files now carry 420 keys: 264 from the bibliography and 156 from filenames.  The committed avocado run (`runs/avocado_2026-06-16_gpt-5.5_builtin-trace/`) cites none of the 37 files: its eight passages come from Ortiz et al. 2025, Dade et al. 2025 and Lira et al. 2022, and its query retrieves the same eight passages, with the same scores, after the change.  `RELEASE_CHECKLIST.md` and `scripts/build_embeddings.py` now list a change of any chunk's paper key as a reason to rebuild the embeddings.  Tests +11: `TestAssignDbMatches` (an entry goes to the best-scoring file wherever it sorts, a tie to the first, and `load()` gives the other file its filename metadata) and `TestBundledCorpusPaperKeys` (420 keys for the 420 bundled files, as many distinct entries as files given one, and the reported files keep their own metadata); nine of them fail with per-file matching, and the other two check what both share.

- **The Zheng and Sun (2023) paper is matched to its BibTeX entry, so every one of the 265 entries now goes to a bundled file.**  Its file in `Papers.zip` was named `Zheng and Sun_The short-range and remote analysis of virtual water trade in China.md`, without the ` - YYYY - ` part of the `Author - YYYY - Title.md` pattern the other 419 files follow, so `RAGEngine.load()` matched it to no entry (`zheng_short_2023` went unused) and indexed it under a filename key with year 0.  It is renamed `Zheng and Sun - 2023 - The short-range and remote analysis of virtual water trade in China.md`, with the authors, year and title of the published article (Journal of Cleaner Production 415, 137831, doi:10.1016/j.jclepro.2023.137831).  Its content and every other entry of the archive are unchanged byte for byte, compressed data included, and it keeps its place in the sort order.  The 420 files now carry 265 bibliography keys and 155 filename keys.  `paper_citation_counts.csv` lists the file under its new name, with the authors and title the name gives.  `scripts/check_oa_status.py`, `scripts/build_paper_metadata_table.py` and `scripts/verify_papers_vs_bib.py` keep the old name: they read the source PDFs and markdown outside the repository, where the file still has it.  Neither this change nor the one above touches a chunk's text or position (10,039 chunks), but the manifest's fingerprint covers each chunk's paper key, so the embeddings were rebuilt with `scripts/build_embeddings.py`: the vectors came out bitwise identical, and only `chunk_embeddings.manifest.json` changes (fingerprint `cb5992e5…` → `20e02d3c…`, `paper_count` 400 → 420).  Tests +2 in `TestBundledCorpusPaperKeys`: every bundled file name follows the pattern, and every entry goes to a file; both fail on the archive as it was.  The suite is now 1,418 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **Seven titles have their publishers' dashes, and the five entries without a journal name it.**  Seven titles of `data/telecoupling_literature.bib` had a hyphen where the published title has an en or em dash: "Russia-Ukraine" (Chai et al. 2024), "2000-2010" (Creutzig et al. 2019), "ecosystem services - A case study" (Kleemann et al. 2020), "East-West" (Leisz et al. 2016), "social-ecological" (Ortiz et al. 2025), "cod-The role" (Sguotti et al. 2023) and "food-energy-water-CO2" (Xu et al. 2020).  They now have the publishers' dashes, from the publisher's page (Nature, Cambridge Core) or, where the page refuses automated access (MDPI, ScienceDirect), the publisher's Crossref record.  Five entries had no `journal` field and now name it: Data in Brief (`al_product_2023`, from its DOI record), Tropical Geography (`al_spatiotemporal_2022`) and Scientia Geographica Sinica (`xu_spatial_2025`, from the journals' sites), Diálogo Andino (`garnero_river_2024`, as Dialnet and the article's own references name it) and ICON (`strecker_kenya_2023`, as the TU/e research portal names it).  `format_recommendations()` prints the journal under each recommended paper.  Dashes are not title words for `RAGEngine.load()`'s matching, and the journal plays no part in it, so every one of the 420 bundled files keeps its key and its score: the 207 chunks under the seven keys (216 before #151 gave each entry to one file) change in their title only, and the chunk fingerprint is unchanged.  Tests +1 in `tests/test_literature.py`: every entry of the bundled bibliography names its journal; on the bibliography as it was, the test names the five entries.  The suite is now 1,405 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **Fourteen bibliography titles copied from file names are now their published titles: no `_` for an apostrophe or a colon, and no lost colon or cut-off end in these.**  These titles of `data/telecoupling_literature.bib` repeat their bundled files' names, with what the names lost: eleven had `_` where the title has an apostrophe or a colon (`China_s` in six, `Niger_s`, `Earth_s`, `refugees_`, `system_s`, and Schmitz et al. 2023's `Organic Foods_ Impactos Amb`, which ran on into the start of the Portuguese title), `al_spatiotemporal_2022` and `persson_patterning_2022` were cut short ("in Anh", "Conservation Pra"), and `persson_patterning_2022` and `al_telecoupling_2024` had lost the colon before their subtitles.  Each now has its published title, from the publisher's or journal's page (Springer, PLOS, SciELO, Conservation and Society, Tropical Geography, World Regional Studies) or, where the page refuses automated access (ScienceDirect, Wiley, ACS), from the publisher's Crossref record, and keeps its publisher's apostrophe (curly in five, straight in five).  Schmitz et al. have the English title "Environmental Impacts of Telecoupling of the Urban Consumption System of Organic Foods", and `al_spatiotemporal_2022` Tropical Geography 42(9)'s "Spatiotemporal Differentiation and the Formation Mechanism of Transnational Women Trafficking in Anhui Province".  Three more titles are cut short and keep their file-name form for now: `al_analysis_2023` ("… A case study of"), `al_drivers_2023` ("… of the Global So") and `friis_land_2017` ("… of the telecoupling framewor").  `RAGEngine.load()` also gives these entries other papers' files, and their published titles would drop one such file each (Mack et al. 2023, Coenen et al. 2023, Easter et al. 2018) below the 0.3 cut-off of the title-word score (0.335 → 0.290, 0.311 → 0.282, 0.333 → 0.261): its chunks would take a filename key, which changes the chunk fingerprint and needs a rebuilt embeddings manifest.  The fourteen changes keep every one of the 420 bundled files' keys: the 353 chunks under the fourteen keys change in their title only, and the chunk fingerprint is unchanged.  `recommend_papers()` now finds "anhui", "province" and "practice" in these titles; they lose only fragments such as `china_s` and the Portuguese "impactos".  Tests +1 in `tests/test_literature.py`: no title of the bundled bibliography contains `_`; on the bibliography as it was, the test names the eleven entries.  The suite is now 1,404 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **Ten titles and fifteen journal names in the bundled bibliography are plain text: RAG citations and `recommend_papers()` no longer show publisher markup, HTML entities or garbled characters.**  Ten `title` fields of `data/telecoupling_literature.bib` held markup or mojibake, and RAG passages (`TextChunk.paper_title`, in the evidence the model reads, the REFERENCES block and the scholar export) and `recommend_papers()` showed them as they were.  Six had the markup of their Crossref records: `<scp>C</scp>hina` (Liu 2014), `<scp>C</scp>entral <scp>V</scp>alley of <scp>C</scp>alifornia` (Marston and Konar 2017), `(<i>Coryphaena hippurus</i>)` (Carlson 2025), `Gastropods<i>Concholepas concholepas</i>(Loco) and<i>Haliotis</i>spp.` with its spaces lost (Castilla et al. 2016), the superscript star `<sup>☆</sup>` (Scott et al. 2024) and the escaped en dash `social&amp;#8211;ecological` (Norder et al. 2017).  The other four, whose titles follow their bundled files' names, held UTF-8 read as Windows-1252: `CÃ“RDOBA` (Garnero 2024, whose title also stopped at "IN"), `loveâ€¦` and `1920â€“2020` (Strecker and Veraart 2023), and a cut-short, garbled Chinese title after the file names' `China_s … framework_` and `… development_` (Sun et al. 2025, Xu and Song 2025).  Each now has its published title, checked against the journal's or publisher's page (for Garnero, the Dialnet record and the article's first page; for the three Wiley articles, whose pages refuse automated access, the Crossref record without its markup).  Garnero's is the full English title of the article in Diálogo Andino 73, "River social-ecological system and the emergency of tourism in Traslasierra (Córdoba, Argentina) in the first half of the 20th century"; Strecker and Veraart's is ICON 28(1)'s "From Kenya with Love… Agents Shaping the Backbone of a Telecoupled Rose System, 1920–2020"; Sun et al. and Xu and Song have the English titles of Acta Geographica Sinica 80(1) and Scientia Geographica Sinica 45(1), as other entries for Chinese-language journals do.  Fifteen `journal` fields, for eight journals (seven of the entries Land Degradation & Development), had `&amp;`; they now write the BibTeX escape `\&`, which the parser already reads as `&`.  No `author` field had any of these.  `recommend_papers()`, which looks for query words inside titles, now finds "china" in Liu 2014, "central", "valley" and "california" in Marston and Konar 2017 and "córdoba" in Garnero 2024; the titles lose only fragments such as `china_s` and `loveâ`.  Keys are unchanged, but `RAGEngine.load()` matches files to entries by title words, so all 420 bundled files were checked: each gets the same key as before, the 10,039 chunks keep their keys, authors, years and order, and the 176 chunks under the ten keys (223 before #151 gave each entry to one file) change in their title only.  The chunk fingerprint is unchanged, so `chunk_embeddings.npy` and its manifest stay as they are.  Tests +5 in `tests/test_literature.py`: no title, author or journal of the bundled bibliography holds a markup tag, an HTML entity or a run of UTF-8 read as Windows-1252 (three tests); the checks find each kind of artifact the ten titles and fifteen journals had, and every non-ASCII character of the bibliography read that way, while passing text such as "SÃO PAULO", "Ny-Ålesund", "79°" and "1920–2020".  On the bibliography as it was, the title and journal tests fail, naming the ten and fifteen entries.  The suite is now 1,403 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **`recommend_papers()` scores a paper's full text by its best retrieved chunk, not the last one listed.**  `_build_fulltext_scores()` turned `RAGEngine.retrieve()`'s results into a `{paper_key: score}` dict with a comprehension, so a paper with several retrieved chunks (up to `max_chunks_per_paper`, default 3) kept the score of whichever came last.  Both retrievers take chunks in score order, setting aside a second chunk from a section already taken and appending those at the end, so a paper's best chunk is listed first and the one kept was a weaker one.  The function now keeps each paper's highest score, as the references block in `core.py` (`_format_references_block`) does.  On the bundled corpus, for four sample queries (avocado, soybean and coffee trade, and "telecoupling trade"), 7 to 14 of the 27 to 40 papers each query retrieved had more than one chunk, and every one of them had been scored by a weaker chunk; that cost a paper up to 0.19 of the 3.0 full-text points with the embedding backend and up to 0.72 with TF-IDF.  The top 5 is unchanged for all four queries with either backend; in the top 10, two neighbouring papers trade places in one query with embeddings and in two with TF-IDF.  Tests +2 in `tests/test_literature.py`: a stubbed retrieval in the order the two passes produce, and a two-paper TF-IDF corpus in which the paper that matches the query best had been scored by its weakest chunk (0.093 for 0.607), below a paper that barely mentions the query.  The suite is now 1,398 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **`scripts/trace_pipeline.py` writes each run to a new dated folder.**  It wrote every run to the fixed folder `runs/avocado_2026-06-16_gpt-5.5_builtin-trace/`, so running it again would have overwritten the committed run the paper describes.  Each run now goes to `runs/avocado_<UTC date>_<UTC time>_<model>/`.

- **ADM1 name matching made fast, with every result unchanged: the ADM1 text scan of the committed avocado analysis takes 1.5 s instead of about 83 minutes.**  In its substring strategies (2 and 3b), `resolve_adm1_code` tested every key of its accented and folded name indexes (3,555 and 3,547 keys of four or more characters) with a regular expression built for that key, and `resolve_country_code`, which the resolver calls first on every query without a country hint, did the same for each of its 445 country names and aliases.  Thousands of distinct patterns overflow the `re` module's cache of 512, so every query compiled them afresh: a query that reached the substring strategies took 0.3 to 0.4 s.  `MetacouplingAssistant._extract_mentioned_adm1_from_text`, which the pericoupling validators and the map builder run over the analysis text, tries every comma part and, when none resolves, every token n-gram of up to five words.  On the committed avocado run's main analysis it makes 16,435 resolver calls, which on main take about 83 minutes (4,986 s, 95% CI 4,806–5,166 s, from 300 of the calls drawn at random and timed on an idle machine), close to the 4,952 s that run's trace records outside its captured model calls (a figure that also holds its two uncaptured web calls); the run's extractor and matching code are main's but for the accent-folding table, and the extractor ran once there (its three regions are the run's "Core subnational regions").  A stack dump found `tests/test_openai_integration.py::TestFullAdvisorIntegration::test_analyze_produces_map_data`, which ran past 27 minutes, in this code; it now passes in under a minute, model calls included.  Both checks now use `str.find` with the boundary test their regular expressions expressed (no ASCII lowercase letter, or for country terms no ASCII lowercase letter or digit, directly before or after the occurrence), and the substring strategies test only the index keys whose letter runs (maximal runs of ASCII lowercase letters) contain the query's or are contained in them; a whole-word match never starts or ends inside a letter run, so no other key can match.  Against outputs recorded on main at cf919fc, `resolve_adm1_code` returns the same value for all 19,858 (query, country hint) pairs checked (the 10,722 the extractor generates for the avocado analysis, the 3,665 the test suite passes the resolver, 178 edge cases and 5,472 variants of every seventh index key; 6,685 resolve to a code), and the extractor makes the same 16,435 calls in the same order and returns the same set, MEX014, MEX015 and MEX016.  The two `str.find` checks agree with their regular expressions on 2,616,729 string pairs, and for 13,596 queries the key filter keeps every key a scan of the whole index accepts, on both indexes.  Tests +6: `tests/test_adm1_name_matching_regression.py` pins `resolve_adm1_code` for 14,421 recorded pairs and the extractor's set for the avocado analysis (`tests/data/adm1_resolve_golden.json`; `tests/data/avocado_main_analysis_response.md` is a copy of that run's response, so re-running the trace harness cannot change the test's input), checks both `str.find` checks against their regular expressions and the key filter against a whole-index scan, and requires 100 unresolvable queries to finish within 5 s (49 s before, 0.01 s now).  The suite is now 1,396 tests (`INTRODUCTION.md`, `docs/REPRODUCING.md`).

- **Run traces now save the abstract call and describe the two web calls they do not capture.**  `write_run_artifacts` wrote prompt and response files only for the main-analysis and map calls; the abstract call was captured (its usage is in `10_pipeline_metadata.md`) but never written to disk.  It is now saved as `11_llm_call_abstract.md`, numbered after `10` so the earlier file numbers stay as they were.  The generated README, the `02` note and the `10` wall-clock label now say that two web-stage model calls bypass the recording proxy: the provider's native web search, and the structured web extraction, which is sent to the unwrapped adapter so that it can use the provider's schema-constrained output mode.  They previously described the extraction as issued by the web-search client and labelled the uncaptured time as retrieval, rendering and parsing only.  The README now calls the prompt builder six-layer.  The committed avocado run (`runs/avocado_2026-06-16_gpt-5.5_builtin-trace/turn1/`) gains `11_llm_call_abstract.md`: the June abstract text was not saved, so the prompt was rebuilt from `09` with the unchanged templates (23,161 input tokens, the same count as the June call) and the response regenerated with `gpt-5.5` on 2026-10-07, as the file states.  That folder's README, `02` note and `10` label carry the corrected wording; its recorded values are unchanged.

- **Four notes of the source-relabel manifest quoted, so every row parses to its seven fields (no value, edge or count changes).**  Four rows of `data/sliver_corridor_relabel.csv`, those of the hosts Gedo, Wajir, Galgaduud and Lamwo, carried a comma inside an unquoted `note`, so Python's `csv` read eight fields against the seven-column header: `csv.DictReader` returned each note cut short after "km" and filed the rest (" verified by live re-run 2026-09-22).") under the `None` key.  The comma entered with the notes' 2026-07-07 wording (#82) and survived their 2026-09-22 update (#131).  The four notes are now quoted, two quote characters each, and every other byte of the file is unchanged.  The build reads only the host, owner and opening columns, and they parse identically before and after (`load_relabel_manifest()`: the same ten hosts, eleven owners and 2×10⁻³° radius, in the same order; the build's relabeled ADM1 polygons hash identically), so the relabel and every edge, length and count are unchanged.  Tests +1: `tests/test_data_csvs.py` parses every CSV under `src/metacouplingllm/data/` in strict mode and requires each row to carry exactly its header's field count; on the file as it was it fails, naming lines 6–9.

- **The source-relabel leaves no zero-width spike, and each owner takes exactly the frontage its host gives up (no edge added or removed; every headline count unchanged; 29 border lengths change).**  The relabel detaches each reviewed sliver corridor by a morphological opening, whose outline meets the host's raw outline at cut points inside raw segments, about 10⁻¹⁶° off the line.  The unit across the border had no vertex there, so the host kept the rest of each such segment as a zero-width spike, which the exact-contact measure counted as its frontage, and the owner's new frontage matched no neighbour's line, so the measure missed it: Lamwo↔Eastern Equatoria read 158.99 km, 8.36 km of it Kitgum's; Kitgum↔Eastern Equatoria 12.92 km for 21.28; Garissa↔Wajir 265.10 km for 229.70 (a 17.7 km spike and slit counted twice); and 9.4 km of the Kenya–Somalia border sat in no edge at all.  Each cut point is now a vertex of every outline through it, so the host, the owner and the unit across the border share the new junction.  A corridor whose cut falls on a raw segment that faces a third unit and ends at a junction closes at that junction (maintainer ruling, 2026-09-22): Salta's corridor, whose cut falls 304.2 m short of the Potosí–Tarija point, and Braničevo's, 13.8 m past the Caraș-Severin–Mehedinți point.  Without the closing the exact measure would have brought back a Salta↔Potosí edge and turned the reviewed non-touching Bor↔Caraș-Severin Danube border into a native contact.  Salta's opening radius returns to the default 2×10⁻³° (maintainer ruling): the 8.2 km of residual Salta↔Potosí contact that had justified 3×10⁻³ was such a spike.  Every group of touching relabels now conserves each neighbour's frontage exactly, the global area drift is below 0.0001 km², and no spike remains.  Border lengths that change include Kitgum↔Eastern Equatoria 12.92 → 21.28 km, Lamwo↔Eastern Equatoria 158.99 → 150.63, Garissa↔Wajir 265.10 → 229.70, Galgaduud↔Mudug 517.58 → 487.85, Lamwo↔Kitgum 173.67 → 153.63, Wajir↔Lower Juba 72.46 → 85.09, Garissa↔Lower Juba 250.37 → 255.59, Mudug↔Ethiopian Somali 44.53 → 46.23, Kajiado↔Kilimanjaro 44.67 → 47.94 and Narok↔Mara 62.58 → 67.47; no `narrow_border` or `potential_artifact` flag changes.  The tolerance sweep of METHODS §2.4 was re-measured with a re-runnable script (`build_data/snap_sweep/snap_sweep_tol.py`, which reproduces the 2026-07-07 record exactly on the relabel before this fix): 8,425 / 8,428 / 8,428 / 8,431 / 8,436 / 8,451 / 8,515.  Braničevo↔Mehedinți, the fabricated edge the relabel removes, now meets at a single point, so the 55 m band holds six pairs; the ≤ 1 km near-miss census keeps its members.  The border-arc record was regenerated in full on the fixed polygons: 31 edges' arcs change, every one an edge of a unit the fix touched; the exact line loses 90 km of spike (1,227,468 → 1,227,377 km), the overlap class shrinks from 11 edges to the four Saint-Louis borders (456 → 444 km), and no screen's nomination changes on any edge.  Tests +3: no spike in any host or owner; Kitgum's frontage measured in full with the two units' total conserved; the two junction closings.  Record: `build_data/sliver_remnant/` (rulings, prototypes, maps, `check_relabel_fix.py`, `relabel_length_delta.txt`).

- **External-review corrections (data + docs).**  An independent model review of the shipped database surfaced five documentation/schema defects, all confirmed and fixed: (1) `build_data/bridge_classified_authoritative.csv` — a required `--full`-rebuild input — is now **tracked in the repository** (SHA-256 verified against the pin before adding), closing the gap where a clean clone could not run the full rebuild; `docs/REPRODUCING.md` now states exactly what a clean clone contains.  (2) The blanket "human map verification of every shipped overlay verdict" claim in PROVENANCE is scoped honestly: it holds for the six pre-rebuild overlays, while the rescreen overlays carry human verification of every ship-affecting disagreement/medium-confidence verdict (~157 rows) and 240/335 high-confidence dual-AI auto-accepts labelled per row — convergent model evidence, not independent ground truth.  (3) "Completeness is fixed by the sweeps" reworded everywhere to **candidate-screen coverage** relative to the datasets' documented floors — not a recall claim against the unknown true adjacency set.  (4) Count drift: METHODS "removed 3" → 4 fabricated edges, "Eleven" → 12 HydroLAKES reclassifications; PROVENANCE note-block counts and one 696 → current (8,467 / 8,088 / 7,769; water-only 698).  (5) `land_gap_overlay_pairs.csv`: the `gap_km` column duplicated `border_km` (Egypt–Libya read "49.38 km" where the documented digitization gap is ~0.4 m) — column dropped (nothing reads it; the true gaps are documented in METHODS §2.4/§4), and a stale label was removed from its `source` strings.  Engine remains a byte-stable no-op; all headline counts unchanged.

### Changed

- **`web_structured_extraction` is on by default, and an explicit `False` is respected.**  It defaulted to `False` but was switched on behind the scenes whenever `web_search=True` and `auto_map=True`, so it could not be turned off in that case.  It now defaults to `True` (it only runs when `web_search=True`), and `False` skips the extra call in every case.  Runs with web search but no map now make one more model call per turn, whose evidence cards are added to the analysis prompt.  In literature-only mode (`coupling_analysis=False`) the notice of ignored options names it only when web search is on.

### Added

- **Water-screen rebuild, 20 km-hold tranche: 2 final water-only flags — the 2,158-pair audit queue closed.**  The 211 pairs first captured only at the 20 km river rung had been held conditional on the 15 km gate; the gate proved **not dry** (8 judge-true among 247 judged 15 km-first-capture pairs — mostly lake borders and NE-absent small rivers, i.e. Natural Earth *selection* effects, not 15 km-wide rivers), so per the standing rule the holds ran as the final tranche (GPT-5.6 Sol research with web, content checks passed → Sonnet judgment: 3 research-true → 3 judge-true).  Outcome: **Brăila↔Tulcea** across the Danube's Măcin branch (dual-AI high-confidence; the July-2023 **Brăila Bridge** — "the first road connection between Tulcea and Brăila counties" — validated by a WB-boundary segment-chain test after the OSM screen missed the 2 km multi-segment suspension structure) and **Central↔Ñeembucú** across the Arroyo Paray (human-accepted 2026-07-13; PY19 "Héroes de 1870" bridge, whose boundary river is a member of both departments' OSM admin relations) ship as bridged flags; Kayunga↔Luwero (Lwajjali, low confidence) human-rejected.  Counts: water-only 696 → **698** (319/379); ADM1 stringent 7,771 → **7,769** (moderate **8,088** unchanged — both new rows bridged); ADM0 (326/320/299) and roll-ups (27) unchanged.  Strictly additive, byte-stable.  With this, every candidate of the rebuild's 2,158-pair Tier-2 audit queue is disposed: 335 shipped / 288 mechanism-rejected / the rest adjudicated not-water-only.
- **Water-screen rebuild, batches b3–b6: 169 further water-only flags — closing the audit queue's main tranche.**  The combined final batches (837 pairs after the mechanism-ledger exclusions) ran the standard cross-vendor two-pass (GPT-5.6 Sol research with verified web access — the new validator content checks passed: 677/837 high-confidence, real citations — → Sonnet 5 adversarial judgment: 239 research-true → **179** judge-true, 62 flips).  Human review of the 35 disagreement/medium rows (2026-07-12): 25 accept / 7 reject / **3 not-adjacent verdicts recorded to the future-edge-audit list** (Osijek-Baranja↔Bács-Kiskun — consistent with its 2026-07-02 water-set demotion — plus one Liberian and one Venezuelan pair; edges retained per the WB-internal-signature rule); +144 dual-AI high-confidence auto-accepts = **169 shipped flags** (all existing edges, zero new).  The four-layer bridge pipeline classified them **103 bridged / 66 not** after 28 OSM-vs-agent disagreements were adversarially rechecked (20 OSM wrong / 7 agent wrong / 1 both) and the geocode + province-polygon layer resolved 14 pin failures: 6 validated as mid-span pins in the WB inter-polygon water strip (<0.75 km from both units — a documented rule for wide-river crossings), 6 corrected to the true on-border structures (incl. the Dunaföldvár Beszédes József híd replacing Baja's Türr István híd, both of whose ends land in Bács-Kiskun via the Danube side-channel anomaly, and the Paklay Mekong bridge in Laos), and 2 flipped to no-bridge (Buliisa↔Nwoya — the Paraa Bridge belongs to Masindi↔Nwoya, separately and correctly recorded; Sabirabad↔Shirvan — the true shared reach is a 1.2 km unbridged Kura stretch).  Counts: water-only 527 → **696** (317/379); ADM1 moderate 8,154 → **8,088**, stringent 7,940 → **7,771**; ADM0 roll-ups 26 → **27** — **MWI↔TZA** joins (the bridged Songwe plus the Lake Malawi/Nyasa median segments), staying in moderate: ADM0 **326**/**320**/**299**; edges (8,467) unchanged.  Strictly additive (339 insertions / 0 deletions), byte-stable, verified vs the frozen baseline.
- **Water-screen rebuild, batch b2: 76 further water-only flags — including the first moderate-view ADM0 change (GUY↔SUR).**  Batch b2 (393 pairs) ran the same Tier-2 protocol (GPT-5.6 Sol research → Sonnet 5 adversarial judgment; the handoff validator enforces **content checks** — template-dominance and a source-citation floor — on every research handoff).  Human review of the 57 disagreement/medium rows (2026-07-12): 43 accept / 13 reject / 1 as-is, incl. **5 human overrides of AI refutations**; +33 dual-AI high-confidence auto-accepts = **76 shipped flags** (all existing edges, 57 domestic / 19 cross-border — zero new edges).  The four-layer bridge pipeline classified them 55 bridged / 21 not; its deterministic geocode + **province-polygon test caught three off-border citations** — the Cuanza EN120 crossing flipped to no-bridge (both bridge sites lie wholly off the Cuanza Norte↔Cuanza Sul shared reach; no crossing exists on the ~50 km river-following boundary), and two crossings corrected to the true on-border structures (Nova vas ob Sotli–Draše over the Sotla — the original citation traced to Slovenia's 2014 statistical-region boundary change — and the Gulu–Kitgum Road Aswa bridge).  Counts: water-only 451 → **527** (214/313); ADM1 moderate 8,175 → **8,154**, stringent 8,016 → **7,940**; ADM0 roll-ups 23 → **26** — **BEN↔NER** (Niger/Mékrou, Malanville bridge) and **CMR↔GAB** (Ntem, bridged) join and stay in moderate, **GUY↔SUR** (Corentyne, ferry-only) joins and drops from moderate, the rebuild's first moderate-view ADM0 change: ADM0 **326**/**320**/**300**; edges (8,467) unchanged.  Strictly additive, byte-stable, verified vs the frozen baseline.
- **Water-screen rebuild, batch b1: 88 water-only borders added (72 flags + 16 recovered edges) via the rescreen overlays — strictly additive.**  Every water-screen threshold was re-anchored (NMAS/NSSDA map-accuracy anchors, measured capture ladders) and the screens re-run over the full edge list with **domestic borders in scope for the first time** and lowered, measured bars: NE river 0.50 at geodesic 2.5/5/10/15/20 km rungs, NE lake 0.40 at geodesic 125/250/500/1,000/1,500 m, HydroRIVERS nomination floor 100 → **10 m³/s** plus the full creek band (which alone yielded 13 genuine borders — discharge is a poor proxy for border-worthiness), HydroLAKES bar 0.6 → **0.5**, and a union-mask non-touching recovery rule (corridor ≥ 0.80 inside NE lakes ∪ geodesic-500 m HydroRIVERS buffer).  Every candidate was **Tier-2 adjudicated** with a cross-vendor two-pass design — research on OpenAI's GPT-5.6 Sol (in the Codex app), adversarial judgment on Claude Sonnet 5 — then gated: medium-confidence verdicts human map-verified, high-confidence dual-AI cross-checked, and proposed new edges screened against the frozen diagonal-lake precedent (18 long-gap diagonals rejected with the precedent cited; 15 sibling rejections by human review).  Batch b1 (420 pairs) ships two new reviewed manifests applied by `scripts/apply_overlays.py`: `data/rescreen_water_overlay_pairs.csv` (**72** existing edges — e.g. the Our/Sauer, Suam, Astarachay — reclassified water-only; flags only) and `data/rescreen_gap_overlay_pairs.csv` (**16** non-touching water borders restored as edges — e.g. the Gambia River, the Elbe Brandenburg↔Niedersachsen, Lac de Biaufond, the Vietnamese Mekong distributaries; `border_km` = geodesic facing-arc length), with per-row `water_type` and full verification provenance in `source`.  Bridge flags for all 88 come from the four-layer bridge pipeline (OSM Overpass screen → agent web verification → adversarial recheck of every disagreement → geocode + province-polygon cross-check): 34 bridged / 54 not.  The change is **verified strictly additive** against a frozen SHA-256 baseline of the pre-rebuild data (no row removed or altered).  Counts: shipped ADM1 edges 8,451 → **8,467** (moderate 8,213 → **8,175**, stringent 8,088 → **8,016**); water-only 363 → **451** (159 with a fixed crossing / 292 without); ADM0 roll-ups 22 → **23** — **DEU↔LUX** joins (the Our/Sauer flag completes the Germany–Luxembourg border as the fully bridged Our–Sauer–Moselle chain), so ADM0 stringent 304 → **303** (326 lenient / 321 moderate unchanged); regions **3,375** and countries **196** unchanged.  Remaining audit batches (b2–b6) extend the same two manifests additively.  Method + evidence: `docs/METHODS_adjacency.md` (ledger + §8), `data/PROVENANCE.md`, `build_data/water_screen_rebuild/`.
- **Geodesic water-buffer re-screen: two water-only borders the degree screens missed (Uruguay River, Dead Sea).**  The three water proximity screens (the 2.5 km river-centerline screen; the ~500 m HydroRIVERS and ~300 m HydroLAKES buffers) had used degree approximations, which under-measure east–west distance at latitude (a raw-degree buffer reaches only `X·cos φ` metres E–W) — the one direction a completeness screen must *not* err.  Re-running all three in true geodesic metres (`GEOD.inv`; a single uniform **500 m** buffer for both HydroRIVERS and HydroLAKES; cos-φ-widened candidate query) reproduces the frozen flag set **bit-for-bit** under a planar control (proving only the metric changed) and surfaces two genuine water-only borders the degree screens had missed: the **Uruguay River** (`ARG008`↔`URY012`, Entre Ríos↔Río Negro — HydroRIVERS coverage 0.46, just under the 0.5 flag bar, vs geodesic 0.54; the Libertador San Martín bridge makes it moderate-pericoupled) and the **Dead Sea** (`ISR005`↔`JOR007`, Southern District↔Karak — HydroLAKES 0.51 at 300 m vs 0.80 at 500 m; no crossing → lenient-only, so it leaves the moderate view).  Both were two-pass adjudicated water-only (1961 Uruguay River Treaty; 1994 Israel–Jordan Treaty Annex I); three further candidates the wider net raised (the Burundi–Rwanda inter-lake connector and two Norway–Sweden segments) were adjudicated mixed and rejected — *thresholds nominate, audits decide*.  Originally shipped as `data/hydro_geodesic_river_overlay_pairs.csv` + `data/hydro_geodesic_lake_overlay_pairs.csv`; both files were later folded into `hydro_water_overlay_pairs.csv` / `hydro_lakes_overlay_pairs.csv` (PRs #82/#84) and deleted (flags only, no new edges).  Counts: water-only **361 → 363** (124/237 → 125/238); ADM1 moderate **8,214 → 8,213**, stringent **8,090 → 8,088**; shipped edges **8,451**, ADM0 (**326**/321/304), and regions **3,375** unchanged.  Method + adjudication: `build_data/geodesic_rescreen/` (`REPORT.md`, `adjudication.json`); `docs/METHODS_adjacency.md` §2.5 units policy and `data/PROVENANCE.md` updated.  No edge-count change.
- **Water-only river screen documented at 2.5 km (from 2.4 km); shipped set proven invariant.**  The river candidate screen flags a cross-border pair when >60% of its shared border lies within *D* km of a major named Natural Earth river centerline.  The documented threshold is standardised to the rounder **2.5 km** (from 2.4 km).  A re-screen over all 1,800 cross-border edges (validated per-sample-point distance cache, correlation 0.84 vs the original `ne_cov`) shows the change is **membership-neutral**: `screen(2.4 km)` = 283 candidates, `screen(2.5 km)` = 284, and the single new entrant — `BWA009`↔`ZAF007` (the Notwane/Ngotwane border, South-East Botswana ↔ North West South Africa) — was already ground-truthed three times in the 5 km/10 km completeness audits as **mixed river-and-land, not water-only** (US State Dept International Boundary Study No. 122, 1972).  It is correctly absent from the shipped set, so the water-only totals (**361** ADM1 = 124/237; **22** ADM0 roll-ups) and every edge count are unchanged — consistent with *thresholds nominate, audits decide*.  Reproducible via `build_data/wide_river_audit/screen_threshold_2p5km.py`; `docs/BRIDGE_CLASSIFICATION_METHODOLOGY.md` and `data/PROVENANCE.md` updated.  No shipped-data change.
- **Pericoupling four-stage rebuild — parameter-free core + source-relabel + HydroLAKES completeness.**  The adjacency database is now constructed by a four-stage pipeline that supersedes the counts of every entry below.  **(1) Topology** — exact-contact rook contiguity on the World Bank geometry alone at **tolerance 0** (`TOPOLOGY_TOL_DEG = 0.0`; the former 5×10⁻⁴° snap survives only as the disputed-overlay tract-touch test), full geodesic border lengths, and **lakes as native edges**: the `ne_10m_lakes` inland-water filter is removed, so `coupling_standard` governs lakes and rivers uniformly with no restoration overlay (`lake_overlay_pairs.csv` deleted; NE lakes are now used for descriptive water-type classification only).  Before contiguity, a new **source-relabel stage** (`scripts/relabel_sliver_corridors.py` + reviewed manifest `data/sliver_corridor_relabel.csv`) reassigns 11 thin border-tracing "sliver-corridor" artifacts across 10 WB host polygons to their true same-country owners by morphological opening — area-conserving, removing every fabricated cross-country edge (e.g. Migori↔Arusha) and recovering the starved real ones (Migori↔Mara 20 → 103 km); the three genuine panhandles (Vennbahn, Courantyne, Dhekelia) are deliberately untouched.  **(2) De-facto connectivity** — the NDLSA disputed-territory overlay (+13 ADM1 / +3 ADM0), unchanged.  **(3) Water classification** — purely descriptive (~2.5 km river-centerline screen; never adds or drops an edge).  **(4) Second-source completeness** — the reviewed overlay manifests, joined by two new ones: `data/hydro_lakes_overlay_pairs.csv` (12 human-verified lake reclassifications — incl. the Dead Sea, folded in from the since-deleted hydro-geodesic lake overlay — from a full-database **HydroLAKES** sweep of all shipped edges — Great Lakes, Lake Malawi median line, Lake Chad, Titicaca, Victoria, Kivu…) and `data/lake_gap_overlay_pairs.csv` (the only two non-touching lake borders: `EST006`↔`RUS061` across Lake Peipus, `ALB022`↔`MNE002` across Lake Skadar); the land-gap overlay shrinks to 5 pairs (the two Kenya–Tanzania survey-line pairs are native at tolerance 0).  The base bridge classification was corrected 312 → **309** rows (Vistula Spit and Konstanz–Kreuzlingen demoted to mixed land borders; one orphan row removed after the relabel deleted its edge) and 10 reservoir names added to `water_body`.  Every stage is a deterministic Python screen whose frozen, human-adjudicated manifests the build replays — no live AI at build time.  Counts: ADM1 **8,451** shipped = 8,425 native + 13 de-facto + 13 overlay-restored (moderate **8,214** / stringent **8,090**), regions **3,375**, countries **196**; water-only **361** ADM1 (**124** with an open fixed crossing / **237** without; 285 river / 76 lake) + **22** ADM0 roll-ups (17/5); ADM0 **326** (moderate **321** / stringent **304**).  Full number-by-number ledger: `docs/METHODS_adjacency.md` §"Construction and the source of every number"; verification: `python scripts/build_all.py`.  (#76)
- **Hydro-water overlay: 18 human-verified water-only borders the Natural Earth screens missed — incl. the Uruguay River, folded in from the since-deleted hydro-geodesic river overlay — (full-database HydroRIVERS cross-check) + 3 base-classification corrections.**  The S2 NE-vs-HydroRIVERS comparison had only ever covered the 48 near-miss pairs; this audit ran it over **all 1,800 cross-border edges** (each border sampled every ~0.5 km against HydroRIVERS v10 within a ~500 m buffer, at discharge tiers 0/10/100 m³/s; `build_data/hydro_full_sweep/`).  36 miss-candidates + 3 disputed pairs were flagged, the 34 un-adjudicated ones two-stage ground-truthed, and **every proposal human map-verified (2026-07-02)**: 17 genuine water-only borders — incl. the **Oder/Neisse** (Brandenburg↔Lubuskie, bridged), **Río Hondo** (Corozal↔Quintana Roo, bridged), **Cavally** (3 pairs), **Mano** (2 pairs), **Kagera** (Muyinga↔East), **Alazani** (Kakheti↔Gakh), **Una/Sava**, **Mur/Kučnica**, **Madeira/Abuná**, **Ireng**, **Ntem**, **Djoua**, **Meli/Moa**, **Maroni/Lawa/Litani** — shipped as `data/hydro_water_overlay_pairs.csv` (flags only, no new edges; 5 bridged / 12 not, 6 / 12 once the Uruguay River was folded in).  The audit also **corrected the base bridge classification**: Pskov↔Ida-Viru reclassified river→lake (the border runs through Lake Peipus), and Osijek-Baranja↔Bács-Kiskun + Eastern Equatoria↔Moyo removed as not water-only (human-verified) — base set 314 → **312** rows, SHA-256 re-pinned; one flag (Comoé↔Western, Tano) human-rejected over the verifier's confirmation.  New ADM0 roll-up **GUF↔SUR** (Maroni, ferry only).  Counts: water-only 337 → **352** (121/231) + 22 ADM0 roll-ups; ADM1 moderate 8,232 → **8,222**, stringent 8,116 → **8,101**; ADM0 moderate 323 → **322**, stringent 305 → **304**; shipped edges 8,453, regions, and the ADM0 matrix unchanged.
- **One-command reproducible database build: `scripts/build_all.py` + unified overlay engine `scripts/apply_overlays.py`.**  The pericoupling database's construction is now cleanly separated from its discovery history: one deterministic geometry build (inputs SHA-256-pinned in `data/PROVENANCE.md` and verified by `--full`) plus one reviewed **correction layer** — the five overlay manifests (88 pair-rows: 72 edge-restoring + 16 water-flag-only) — applied in a single idempotent pass by the new engine (fixed registry order; water rows and the ADM0 roll-up computed once, eliminating the former order-fragility where three scripts truncated `water_separated_pairs.csv`).  `python scripts/build_all.py` re-derives and verifies every headline count from the shipped data; `--full` rebuilds from the pinned GeoPackages.  The engine reproduces the shipped CSVs **byte-identically** from the raw build state and is a byte-stable no-op on shipped data (guarded by the new `tests/test_apply_overlays.py`).  The five per-overlay apply scripts (`apply_river_gap/wide_river/lake/land_gap/audit_water_overlay.py`) are superseded and removed; the manifests are now the authoritative correction data.  `docs/METHODS_adjacency.md` and `data/PROVENANCE.md` restructured to lead with construction and present the audits as the discovery/validation record.  Shipped data unchanged (byte-identical).
- **Audit-water overlay: three screen-missed water-only borders, human-verified (Shirak↔Kars, Vratca↔Olt, Kagera↔Ntungamo).**  The 10 km completeness sweep's verification was completed with a second adversarial pass over the 78 single-pass candidates, so **all 125** candidates now carry two independent verdicts (verdict flips on 11/125 ≈ 9% — ~17% within the borderline 47, ~4% among the rest; artifacts in `build_data/wide_river_audit/`).  The **12** pairs with a flip or a positive verdict were adjudicated by **human map review (2026-07-02)**: nine confirmed mixed river+land (status quo), and three confirmed genuine water-only borders the Natural Earth screens missed — **Shirak↔Kars** (`ARM007`↔`TUR045`, ~109 km on the Akhurian/Arpaçay incl. its reservoir; `has_bridge=True` — a completed crossing on a politically closed border counts), **Vratca↔Olt** (`BGR028`↔`ROU031`, a 17.4 km Danube main-stem span entirely absent from the NE river list, confirmed against HydroRIVERS at 90 m median offset; ferry only), and **Kagera↔Ntungamo** (`TZA006`↔`UGA094`, a 402 m Kagera-thalweg arc at the RWA-UGA-TZA tripoint; no crossing).  Shipped as `data/audit_water_overlay_pairs.csv` + idempotent `scripts/apply_audit_water_overlay.py`; all three are existing edges, so the overlay adds water-only flags only (no new edges).  Counts: water-only set 334 → **337** (116 with a fixed crossing / 221 without); ADM1 moderate 8,234 → **8,232**, stringent 8,119 → **8,116**; shipped edges **8,453**, regions, and the ADM0 matrix unchanged (Shirak↔Ardahan keeps ARM↔TUR mixed at ADM0).
- **Land-gap overlay: two survey-line borders the offset corridor hid (Kajiado↔Kilimanjaro, Narok↔Mara).**  Auditing all **87** pairs a looser snap tolerance would add (recovered-length diagnostic per pair; `build_data/snap_extras_audit/`) confirmed every one shows the gap-corridor signature and every cross-border case lies inside the ground-truthed near-miss set — and surfaced two long offset corridors on the straight-surveyed Kenya–Tanzania border whose dry-land adjacency lay outside the earlier river audit's scope: **Kajiado↔Kilimanjaro** (`KEN010`↔`TZA011`, ~54 km, Loitokitok–Rombo) and **Narok↔Mara** (`KEN033`↔`TZA016`, ~70 km, Maasai Mara–Serengeti), both within ~100 m gaps (the two national renderings of the same survey line).  Human map verification confirmed both as genuine land borders; they are restored by the **land-gap overlay** (`data/land_gap_overlay_pairs.csv`, applied idempotently by `scripts/apply_land_gap_overlay.py`).  Unlike the water overlays these are ordinary land edges, pericoupled under every `coupling_standard`.  Counts: ADM1 8,451 → **8,453** shipped (moderate 8,232 → **8,234**, stringent 8,117 → **8,119**); ADM0, regions, and the water-only set unchanged.
- **ADM1 name resolver: transliterate letters NFKD cannot decompose.**  `_fold_diacritics` now maps the handful of standalone letters that Unicode NFKD cannot decompose into letter + combining mark (Ł/ł, Đ/đ, Ø/ø, Ð/ð, Þ/þ, Æ/æ, Œ/œ, ß, ı) to their conventional ASCII transliterations, so native-script queries such as `Łódź` → `POL003` and `Đắk Lắk` → `VNM016` resolve the ASCII names the database stores (previously they returned `None` while their ASCII forms worked).  Ordinary combining-mark folding (`Jõgeva`→`Jogeva`, `Michoacán`→`Michoacan`) is unchanged.  Regression test added.
- **Lake-gap addition: Jõgeva↔Pskov across Lake Peipus.**  The near-miss audit's one wide-lake case — Jõgeva maakond (Estonia) ↔ Pskovskaya Oblast (Russia), whose shores the World Bank source digitizes as non-touching (gap ~0.0 km, facing arc ~0.5 km, lake fraction 1.00 in both river layers) — was manually verified as a genuine mid-lake border and added to the lake overlay as its 64th pair (`water_type=lake`, no fixed crossing → pericoupled under `lenient` only).  This closes the last audited residual case of the near-miss audit.  Counts: ADM1 shipped edges 8,450 → **8,451** (moderate 8,232 and stringent 8,117 unchanged); water-only set 333 → **334** (115 with a fixed crossing / 219 without); ADM0 unchanged.
- **Lake overlay: `coupling_standard` now governs lake borders exactly like river borders.**  The geometry build's lake filter drops pairs that meet only across a lake (mid-Great-Lakes states, Lake Victoria districts), which made the water-only policy river-only in practice: a *bridged* lake pair (e.g. Flevoland↔Noord-Holland via the Houtribdijk) could never be pericoupled, because the loaders only subtract from the base graph — the long-documented Flevoland limitation.  The reviewed **lake overlay** (`data/lake_overlay_pairs.csv`, applied by `scripts/apply_lake_overlay.py`) restores all **63** audited lake-only ADM1 pairs (the Natural Earth lake-filter candidate set; every pair carries the OSM + web + manual `has_bridge` review from the bridge-classification pipeline) as edges, so the three standards apply uniformly to water borders of both kinds: `lenient` keeps every water border, `moderate` (default) keeps only those with a fixed crossing open to traffic, `stringent` keeps none.  Of the 63, **3** are bridged and so join the default view — Flevoland↔Noord-Holland (Houtribdijk N302 / Stichtse Brug A27 / Flevolijn rail), Flevoland↔Gelderland (Nijkerkerbrug), and Södermanland↔Uppsala (Hjulstabron, Riksväg 55 across Mälaren) — resolving the Flevoland limitation; Flevoland↔Utrecht correctly stays lenient-only (the Stichtse Brug lands in Noord-Holland).  The ADM0 matrix gains the one country pair whose only contact is a lake: `COD`↔`TZA` across Lake Tanganyika (lenient-only).  Counts: ADM1 shipped edges 8,387 → **8,450** (moderate 8,229 → **8,232**, stringent **8,117** unchanged), regions 3,373 → **3,375** (the island districts Kalangala and Buvuma gain their first edges); ADM0 shipped 325 → **326** (moderate **323** and stringent **305** unchanged); water-only roll-ups 20 → **21** ADM0.  Two guard tests and a lake-behavior test added.
- **Wide-river overlay: 13 reviewed water-only ADM1 pairs the 2.4 km screen missed.**  The water-only candidate screen flags a border when >60% of it lies within ~2.4 km of a major Natural Earth river centerline; this under-counts *very wide* rivers (chiefly the Danube), whose World-Bank border weaves >2.4 km from the mapped centerline.  Re-screening the candidate net at **5 km** and ground-truthing every new candidate per-pair (LLM research + adversarial verification) recovered **13** genuine water-only pairs — 8 Bulgaria↔Romania Danube spans plus the Ruvuma (Niassa↔Ruvuma), Bojana (Shkodër↔Ulcinj), Moselle (Rheinland-Pfalz↔Grevenmacher), Tumen (Hamgyŏng-bukto↔Primorsky Kray), and Zambezi/Kazungula (Chobe↔Southern); 54 other 5 km candidates were rejected as mixed river+land, vindicating the conservative screen.  They are restored as the reviewed **wide-river overlay** (`data/wide_river_overlay_pairs.csv`, applied by `scripts/apply_wide_river_overlay.py`); all are existing edges, so the overlay adds a water-only flag only (the **8,387** edge total is unchanged).  Of the 13, 6 have a fixed crossing (kept under `moderate`) and 7 are ferry-only.  One of the six bridge calls rests on domain confirmation rather than web verification alone: public documentation of the Niassa↔Ruvuma crossing (Unity Bridge 2, Mkwenda/Matchedje) is conflicting, and the audit's initial conservative call was `has_bridge=False`; the shipped `has_bridge=True` follows domain confirmation (2026-06-29) that at least one fixed crossing exists on this border.  Shipped water-only set 320 → **333** (115 with a fixed crossing / 218 without); default-view edges ADM1 8,236 → **8,229** (moderate) and 8,130 → **8,117** (stringent); ADM0 water-only roll-up 17 → **20**, stringent 308 → **305** (moderate/lenient unchanged).  Full method + audit in `paper/SUPPLEMENT_river_border_audit.md`.
- **River-gap overlay: 6 reviewed cross-border river-separated ADM1 pairs.**  The strict rook-contiguity build omits cross-border pairs separated by a river when the World Bank source digitizes the two opposite banks as non-touching polygons.  An audit of all 48 cross-border near-miss pairs (within ~1 km, not touching) — a Natural-Earth-vs-HydroRIVERS cross-check on all 48, with the 29 pairs either river layer flags as water or maritime individually ground-truthed against authoritative border geography and the other 19 (dry slivers on which both river layers and the build agree there is no water feature) accepted as correctly omitted on that layer agreement — recovered **six** genuinely omitted river-separated pairs (Galați↔Odesa and Tulcea↔Odesa across the Danube, Caraș-Severin↔Borski across the Danube at the Iron Gates, Cahul↔Vaslui across the Prut, Saarland↔Grevenmacher across the Moselle, French Guiana↔Marowijne across the Maroni).  They are restored as a reviewed authored overlay (`data/river_gap_overlay_pairs.csv`, applied by `scripts/apply_river_gap_overlay.py`), analogous to the disputed-territory overlay, so the geometry-derived base stays pure.  All six are water-only pairs governed by `coupling_standard` (only the bridged Moselle pair is exposed under the default `moderate`).  This raises the shipped ADM1 graph to **8,387** pairs (**8,236** under moderate) and the water-only set to **320** (109 with a fixed crossing / 211 without); the ADM0 matrix is unchanged.  Three further audited cases were already represented under their correct ADM1 units (the flagged near-miss pair was a tripoint/wrong-unit artifact), and the remaining near-miss pairs are correctly omitted (tripoint corners, sea straits, dry-land/internal boundaries, and one wide-lake case).  Full audit in `paper/SUPPLEMENT_river_border_audit.md`.

- **`de_facto_borders` / `coupling_standard` are now configurable on `MetacouplingAssistant`.**  The post-analysis pericoupling validators previously hardwired the database defaults; the assistant now accepts `de_facto_borders` (default `True`) and `coupling_standard` (`"stringent"`/`"moderate"`/`"lenient"`, default `"moderate"`) constructor params and threads them into both the country-level and ADM1 validators.  So a study using a stricter or looser border policy gets validation that matches: e.g. with `coupling_standard="stringent"` a river-only neighbour (Romania↔Moldova) is validated as telecoupled rather than pericoupled.  An invalid `coupling_standard` raises `ValueError` at construction.

- **Built-in run tracing for `MetacouplingAssistant` (on by default).**  Every `analyze()` / `refine()` now captures a `RunTrace` and writes a folder of human-readable artifacts (`00_run_config.md` … `10_pipeline_metadata.md` + `README.md` + `map.png`) — the same layout the `scripts/trace_pipeline.py` harness used to produce externally, now produced by the package itself.  The trace records every model call (prompts, response, token usage, duration), the pipeline intermediates (raw web results, RAG chunks, parsed analysis, map data, formatted output), and run metadata (model, git SHA, environment).  It is attached to the result as `result.trace` (a `RunTrace`); `trace.out_dir` is the artifact folder.  Controlled by two constructor args: `trace` (default `True`; set `False` to disable, or the `METACOUPLINGLLM_DISABLE_TRACE` env var) and `trace_dir` (default `runs/<utc>_<slug>/`, gitignored; multi-turn runs write `turn1/`, `turn2/` …).  Tracing never raises into the caller — a write failure leaves the analysis result intact with `trace.out_dir=None`.  Internally the LLM client is wrapped in a recording proxy, so all providers are captured uniformly; `scripts/trace_pipeline.py` is now a thin driver over this built-in.  This also makes the package's reproducibility/auditability story real rather than harness-only.

- **ADM1 English-exonym alias table (`adm1_aliases.csv`) + Strategy 0 resolver.**  A new pre-validated CSV ships 1,145 English exonyms and alternative spellings for 863 WB ADM1 regions across 136 countries (e.g. `"bavaria"→DEU002`, `"tuscany"→ITA016`, `"saxony"→DEU013`, `"andalusia"→ESP002`, `"brittany"→FRA007`).  `resolve_adm1_code` now tries this table first (Strategy 0) before the existing name/substring strategies, so natural English names resolve without needing the exact WB canonical form.  The CSV is validated by deterministic rules (N0/G/S1/W1/DR/R1/O1/X1/U1/U2/U3/D0/C1); the country filter is always respected — a hint that doesn't match the alias's country falls through gracefully.  New public `get_adm1_aliases(code)` getter returns the alias keys for any ADM1 region.  The build script (`scripts/build_adm1_aliases.py`) and its companion validator (`scripts/validate_adm1_aliases.py`) are included for full dataset provenance.  (#60, #61)

- **`build_adjacency` — auto-fill the `adjacent` flag from the bundled pericoupling DB.**  New helper in `metacouplingllm.indicators` that bridges the curated ADM0 / ADM1 pericoupling databases (§8) with the indicator pipeline: pass a table of `origin_id` / `destination_id` pairs and it fills `adjacent` with `1` (pericoupled / bordering) or `0` (telecoupled / not bordering).  Works at country level (`level="adm0"`; IDs may be country names or ISO alpha-3) and subnational level (`level="adm1"`; IDs may be WB ADM1 codes like `MEX008`, region names like `Chihuahua`, or `"Region, Country"` like `Chihuahua, Mexico`).  Self-pairs are dropped — *entity-level*, so the same place written two ways (a code and a name, e.g. `MEX008` and `Chihuahua, Mexico`) is recognised as one and dropped, not mislabelled — and duplicate pairs collapsed; any ID the database cannot resolve is left as `<NA>` and reported in a single `UserWarning` (never silently assumed telecoupled).  `de_facto_borders` / `coupling_standard` pass through to the lookups, and the result plugs straight into `classify_coupling`.  Documented in MANUAL §16 ("Auto-filling `adjacent` from the bundled database") with a verifying test.  As part of this, `classify_coupling` now treats a `<NA>` / `NaN` adjacency flag as not-adjacent (previously `bool(NaN)` was truthy in the symmetric-set build).

- **Trace `README.md` now documents the artifact-numbering convention.**  Each run's generated `README.md` gained a "Reading this trace" note explaining that files are numbered by *pipeline stage* (the order steps run), not by model-call order — so the structured web-extraction call is `02` because it runs during the web-search stage, before the main analysis — and that the `LLM calls` count and the `10_pipeline_metadata.md` token table include only calls captured through the assistant's `chat()` proxy (the web-extraction call is *summarized*, with raw inputs/outputs in `01`/`03`, not chat-captured).  The artifact table's previously-empty Description column is now filled in per file.

### Fixed

- **ADM1 alias/resolver follow-up from an Opus adversarial double-check of #59/#60 (3 code defects + 33 bad aliases removed).**  A full multi-agent re-review of both ADM1 PRs surfaced — and this change fixes — defects that re-introduced the very "confident wrong answer" class #59 set out to eliminate: (1) **Folded shadow** — the alias validator's uniqueness rules only consulted the *accented* name index, so `resolve_adm1_code("ash sharqiyah")` resolved to **Oman (OMN002)** instead of **Saudi Arabia (SAU008)** with no hint; a new fold-aware no-hint rule (`X1`) drops any alias whose key resolves (no hint) to a different region, and `ash sharqiyah` now correctly returns `SAU008`.  (2) **Direction-B substring hole** — bare tokens `"york"` / `"hampshire"` / `"brunswick"` resolved to New York / New Hampshire / New Brunswick because the "New X" guard only fired in Direction A; `_substring_match` now rejects a query preceded by a distinguishing qualifier in *either* direction (hyphen-aware, so the French `nouveau-brunswick` is caught too).  (3) **Loader fragility** — a malformed `adm1_aliases.csv` raised inside `_ensure_loaded` and broke *all* ADM1 lookups; `_load_adm1_aliases` is now `None`-safe and degrades to "no Strategy 0".  On the data side, a curated review denylist (`DR`) removes 51 out-of-scope aliases (wrong-region pointers like `loire valley`→Pays-de-la-Loire and `jubaland`→a single region; capital-city-for-region namesakes like `mosul`/`new delhi`; historical names like `smyrna`/`mysore`; acronyms like `gbao`/`snnpr`) while deliberately keeping four still-ubiquitous former names (`saigon`, `rangoon`, `orissa`, `pondicherry`).  Net: the shipped table drops from 1,178 to 1,145 validated aliases.  Provenance counts corrected (was "67 countries / 886 regions"; actually 136 countries / 863 regions).  (#61)

- **ADM1 region-name resolver no longer returns a confident wrong answer for "name + extra word" queries.**  `resolve_adm1_code` (and therefore `build_adjacency(level="adm1")`, the subnational map validators, and any `"Region, Country"` lookup) used a loose *bidirectional* substring match: a query that merely *contained* a canonical region name as a whole word resolved to that region regardless of the surrounding words — so `resolve_adm1_code("Mexico City", country="Mexico")` returned `MEX015` (the *State* of México) instead of CDMX, and `"New Mexico"` (a US state) likewise mapped to a Mexican state.  The match is now **direction-aware** (`_substring_match`): a short query inside a longer official name (e.g. `Michoacan` → `Michoacán de Ocampo`) is still accepted, but a query padded with a meaningful extra word is rejected (`None`); only administrative / connector words (`State`, `of`, …) are tolerated.  An added **ambiguity guard** also makes a query that substring-matches more than one distinct region return `None` instead of the arbitrary first match (e.g. `Carolina` → North vs South Carolina).  (#59)

### Docs

- **Clarified the RAG corpus description (full text vs structured summaries).**  The INTRODUCTION described the 420-paper corpus as "full text for the 296 open-access papers, structured summaries for the 124 non-open-access papers", which read as if all 296 OA papers were full text.  In fact the corpus splits by what can be *redistributed*, not by topic or OA status: **192 papers are indexed as full text** and the **other 228 as structured paraphrased summaries** (metadata + key findings, no source text) — those 228 being papers that cannot be redistributed in full, i.e. paywalled articles (124) *and* open-to-read articles under restrictive licences (104).  Reworded the three INTRODUCTION mentions (feature list, §4.3, bundled-data inventory) accordingly.  Also **introduced the RAG corpus in the MANUAL** for the first time — a new "What's in the RAG corpus" note in §5 (size, full-text/summary split, pointer to PROVENANCE) plus a clarifier in §9 — since the MANUAL previously described only the separate 265-article recommendation database, which a reader could mistake for the RAG corpus.  (#63)

- **Documented the ADM1 English-exonym alias table in MANUAL + INTRODUCTION.**  The user-facing docs now describe the alias capability added in #60/#61: the MANUAL ADM1 API table notes that `resolve_adm1_code` resolves English exonyms / alternative spellings (Bavaria→DEU002, Tuscany→ITA016) and adds a `get_adm1_aliases(code)` row; the subnational-validator troubleshooting note mentions exonym recognition; and both the MANUAL ADM1 section and INTRODUCTION §4.5 + the bundled-data inventory now list `adm1_aliases.csv` (1,145 aliases · 863 regions · 136 countries).  (#62)

- **MANUAL §16 reworked around file-based input.**  Formulas now lead the section; a new "Preparing your data (CSV or Excel)" subsection documents the flows + adjacency table schema, the column-name kwargs, and the openpyxl-for-xlsx caveat; and the worked example now reads shipped sample files (`examples/brazil_soybean_flows.csv`, `examples/brazil_soybean_adjacency.csv`) via `pd.read_csv` instead of an in-line DataFrame literal.  A new `test_shipped_indicator_csvs_match_manual` runs those sample CSVs through the pipeline and asserts the documented indicator values (IFS/PFS/TFS 0.1/0.2/0.7, MFE 0.73, IFCI 1.00, PFCI 0.25, TFCI 0.33).

- **MANUAL accuracy pass (55 verified fixes + 2 §17 gaps).**  A full
  code-grounded scan of MANUAL.md (every claim checked against source /
  live runs, each finding adversarially re-verified) surfaced 9 high-,
  26 medium- and 20 low-severity issues; all are fixed.  Highlights:
  repaired broken examples (§7 structured-data access now uses the real
  `iter_*` API; §7 `format_component` valid names; §17 end-to-end
  workflow — `row_count` key, DataFrame input to `interpret_results`,
  adapter instead of nonexistent `advisor.llm_client`; §14
  `web_map_signals` is an output field, not a kwarg); replaced the §7
  sample report with the real coupling-first numbered layout; updated
  §8 to the moderate-default counts (322 exposed of 325) and §12
  pericoupling signatures to show `de_facto_borders` +
  `coupling_standard`; removed the fictional `DuckDuckGoBackend` class
  (3×); corrected `blocked_domains` / `search_context_size` defaults
  and the auto-enabled `web_structured_extraction`; documented the
  MFCI edge-case conventions, the long-format `compute_mfci` output,
  six flow categories (organisms was omitted), the
  `attrs.get("llm_classify_trace")` pattern, the §10 disputed-overlay
  legend entry, and the abstract's standalone (citation-free) design.
  Every corrected executable claim was re-run live (15/15 pass).

- **Executable-docs CI guard (`tests/test_docs_examples.py`).**  Turns
  the accuracy pass into a build break: every fenced `python` block in
  MANUAL.md must compile, and an allowlist of deterministic sections
  (§7 structured access + formatting, §8 standalone pericoupling, §16
  worked example incl. `group_cols`) is *executed* with assertions that
  the documented outputs still match the package.  Allowlisted blocks
  are checked to stay LLM/network-free.

### Changed

- **Indicator naming + provenance finalised (pre-publication).**
  (1) The three indicator families are now the **Metacoupled** Flow
  Shares / Flow Evenness (MFE) / Flow Concentration Index (MFCI) —
  "Metacoupled", not "Metacoupling", modifying the flows being
  measured.  (2) Partner-count columns renamed `m_I`/`m_P`/`m_T` →
  **`n_I`/`n_P`/`n_T`** (long format `m_partners` → `n_partners`) to
  match the MFCI formula's $n_{ic}$ and the n in `effective_n_partners`.
  (3) `ENP_I`/`ENP_P`/`ENP_T` are spelled out as the **Equivalent
  Number of Intra-/Peri-/Telecoupled Partners**.  (4) Provenance
  corrected to the earliest sources: normalised HHI per **Hannah & Kay
  (1977)** (replacing Cracau & Lima 2016) and ENP per **Laakso &
  Taagepera (1979)**; Shannon (1948) and Hirschman (1945) unchanged.
  Applied across the indicators code, `write_methods` prompt, MANUAL,
  INTRODUCTION, README, and references.

### Added

- **`__version__` now derives from the installed distribution metadata**
  (falling back to `pyproject.toml` for source-tree imports), so it can
  no longer drift from the packaged version the way the hardcoded
  `"0.1.0"` had (actual version: 0.1.3).

### Fixed

- **Italy↔Vatican corrected from water-only to a land border.**  The Lazio↔Vatican pair (`ITA007`↔`VAT001`) was geometrically mis-flagged as a Tiber water-only crossing and so was wrongly dropped under the default `coupling_standard="moderate"`.  The Vatican is a ~2.7 km land enclave within Rome (the Tiber is ~0.6 km away, not the border), so it is now a land border, pericoupled under every standard.  Shipped water-only counts: ADM1 315→**314** (108/206), ADM0 18→**17** (15/2).  Default-view effective edges: ADM1 8,234→**8,235**, ADM0 322→**323**; stringent ADM1 8,129→**8,130**, ADM0 307→**308**.  Regression test added.

- **3-letter acronyms no longer count as country mentions.**
  `get_country_name()` returns the input code itself for unknown codes,
  so the truthiness checks in the ADM1 mention-extraction and relevance
  guards treated any all-caps token (`GDP`, `USD`, `PNG`…) as a country
  mention — which could activate the relevance guard and suppress a
  directly-named region.  All three sites now use an explicit
  `ISO_ALPHA3_NAMES` membership check; 2 regression tests added.

- **`coupling_standard` for water-separated adjacency (`stringent` /
  `moderate` / `lenient`, default `moderate`).**  The pericoupling loaders
  (`pericoupling.py`, `adm1_pericoupling.py`) accept `coupling_standard`,
  orthogonal to `de_facto_borders`.  For the 314 ADM1 (and 17 rolled-up ADM0)
  pairs that share **only** a river/lake border, `moderate` (the new default)
  keeps a pair only if a **fixed crossing open to traffic** links the two units;
  `stringent` drops every water-only pair; `lenient` keeps all (the prior
  behaviour).  So Kinshasa↔Brazzaville (Congo, ferry only) is no longer
  pericoupled by default, while the Rio Grande and the Mekong Friendship-bridge
  crossings remain.  Bridge presence was classified from OpenStreetMap and then
  **independently verified** (web search + a geometric province check + manual
  review); see `data/water_separated_pairs.csv` and
  `docs/BRIDGE_CLASSIFICATION_METHODOLOGY.md`.  ADM1 pericoupled edges under the
  default fall 8,381 → **8,235**; ADM0 country pairs 325 → **323**.  A
  structurally complete bridge on a politically *closed* border still counts
  (pericoupling is structural; under-construction links do not).

- **`de_facto_borders` toggle for disputed-territory adjacency.**  The
  pericoupling loaders (`pericoupling.py`, `adm1_pericoupling.py`) now accept
  `de_facto_borders` (default `True`).  WB's standard boundary layers exclude
  the NDLSA disputed-areas tracts, opening multi-km gaps between neighbours that
  meet only across a de-facto line of control.  The shipped data is the
  **de-facto** view (disputed land folded into its de-facto administrator),
  which at ADM0 treats China–Pakistan, Israel–Syria, and Morocco–Mauritania as
  adjacent (3 country pairs).  At ADM1 the overlay is derived **independently** —
  country adjacency does not imply province adjacency — from a separate authored,
  geometry-validated tract→province map, yielding **13** subnational pairs (e.g.
  Arunachal Pradesh↔Tibet, Northern↔Quneitra (Golan), Guelmim-Oued Noun /
  Laâyoune↔Mauritania (Western Sahara), Haa↔Tibet (Doklam)).  China–Pakistan has
  **no** ADM1 pair: Gilgit-Baltistan and Ladakh/J&K are disputed territories
  excluded from WB's ADM1 layer (not provinces), so that relationship is carried
  at ADM0 only.  Passing `de_facto_borders=False` returns the strict
  standard-layer view, which omits the overlay (3 ADM0 + 13 ADM1).  Both levels
  are **derived from geometry at build time** by `derive_disputed_overlay()`,
  which validates every authored unit against the tract polygons so a mislabel
  fails loudly instead of silently dropping a pair (this surfaced the
  previously-missed Western Sahara → Morocco fold and the subnational pairs hidden
  behind already-adjacent countries, e.g. Arunachal Pradesh↔Tibet).  The applied
  pairs ship in `data/disputed_overlay_pairs.csv` and the full per-tract candidate
  audit in `docs/ndlsa_tract_audit.csv`.  Attributions are authored (the source's
  sovereignty field is empty for every tract) and encode physical coupling, **not** a legal claim —
  see `data/PROVENANCE.md` and `docs/METHODS_adjacency.md`.  ADM1 edge count
  8,368 → 8,381 (13 overlay edges); ADM0 adds Morocco–Mauritania, 324 → 325.

### Fixed

- **Malta snapping-tolerance false positive removed.**  The ~55 m snapping
  tolerance bridged a ~31 m gap between Balzan (`MLT002`) and Iklin (`MLT019`),
  which do not share a frontier, fabricating a spurious ADM1 edge.  It is now
  dropped via `_ADM1_FALSE_POSITIVE_DENYLIST` in the build script (ADM1 edge
  count 8,369 → 8,368, before the de-facto overlay).  Added
  `docs/METHODS_adjacency.md` documenting the rook-contiguity rule, the
  snapping-tolerance and river-buffer sensitivity analyses, and the
  tolerance-sensitive-band audit.

- **Cross-country folded-name ambiguity in `resolve_adm1_code`
  (follow-up to #45/#50).**  Two ADM1 provinces fold to the same
  name across different countries — the DRC stores its province
  accented as `Équateur` (`COD013`) while the Central African
  Republic stores its unaccented as `Equateur` (`CAF002`).  A bare
  `Equateur` query previously resolved arbitrarily to `CAF002`
  (an exact Strategy-1 match), silently returning the wrong
  country.  A new `_is_cross_country_folded_collision` guard makes
  an unaccented query whose accent-folded spelling is shared across
  countries return `None` unless a `country` hint is given; an exact
  accented query (`Équateur`) and any hinted query are unaffected.
  Data-driven, so future cross-country collisions are covered
  automatically.

### Changed

- **Pericoupling databases regenerated from World Bank Official
  Boundaries (2026-05-14) + ISO-3 modernization (PR #50).**
  - Both bundled adjacency datasets rebuilt by a new committed,
    reproducible build script (`scripts/build_pericoupling_db.py`)
    using a strict shared-land-border method: STRtree adjacency,
    inland-water filter (open-water meetings dropped, shore/river-
    following borders kept), **geodesic kilometre** border lengths
    (replacing latitude-distorted degrees), and an explicit disputed-
    border allowlist (`CHN/PAK`, `ISR/SYR`). ADM1: 8,290→**8,369**
    edges, 3,366→**3,373** regions, 195→**196** countries. ADM0:
    308→**324** land-border pairs on 264 units.
  - `countries.py` **migrated from legacy to current ISO 3166-1
    alpha-3** codes (`ZAR`→`COD`, `ROM`→`ROU`, `YUG`→`SRB`,
    `TMP`→`TLS`) and extended with the 44 codes the new data uses, so
    every ISO code in the bundled CSVs resolves. The legacy→package
    remap in `visualization/worldmap.py` (`_ISO_CODE_FIXES`) is
    removed — map geometry and classification now share one modern
    vocabulary. A new guard test asserts every CSV ISO code resolves.
  - Provenance, method, and known limitations (disputed-area
    allowlist, river-separated province pairs, Flevoland polder)
    documented in `data/PROVENANCE.md`.

- **RAG embeddings relevance floor raised 0.3 → 0.60 (PR #49).**  The
  backend-aware `rag_min_score` default for the embeddings backend
  (BGE-base cosine) is now `0.60` instead of `0.3`
  (`knowledge/rag.py`); the TF-IDF fallback floor (`0.01`) is
  unchanged.  This favors precision over recall — only strong matches
  are retrieved.  The two backends score on different scales, so a
  value tuned for embeddings (0.60) would filter out ~everything on
  TF-IDF; the floor stays backend-specific.

### Docs

- **INTRODUCTION / MANUAL / README accuracy pass (PR #49).**
  - §3 architecture diagram: web-search box relabelled from
    `(DuckDuckGo)` to `(native + DuckDuckGo)` (DDG is the *fallback*,
    not the only backend); Map Generator `(world/ADM1)` → `(ADM0/ADM1)`;
    `Pericoupling Validation` → `Coupling Validation` (matches the
    `COUPLING DATABASE VALIDATION` output block and the parallel
    MANUAL diagram).
  - RAG corpus described accurately: "420 papers" with **full text
    for the 296 open-access papers and structured summaries for the
    124 non-open-access papers** (was the inaccurate "420 full-text
    papers"; the OA/non-OA split is recorded in
    `paper_citation_counts.csv`).
  - RAG retrieval description: "at most one chunk per paper" corrected
    to the real per-paper cap (default 3, configurable via
    `rag_max_chunks_per_paper`); added the backend-aware `rag_min_score`
    note (0.60 embeddings / 0.01 TF-IDF); example snippets bumped
    `rag_min_score=0.15` → `0.60`.
  - "Structured web map hints": clarified that "validated" means the
    extracted countries/flows are grounded (resolve to a real
    country/union + cite a real retrieved snippet, confidence ≥ 0.7),
    not that the spillover *role* is validated.
  - Literature DB described as "265 empirical journal articles
    (2013–2025)" (all `@article`; year range verified).
  - `(result, LLMTrace) … per spec §15.4` cross-reference (no such
    section/spec exists) repointed to MANUAL §17 "LLM-Assisted
    Indicator Helpers"; dangling `spec §15.4` refs inside MANUAL
    removed.
  - `Option A integration with classify_coupling()` reworded to
    "Automatic LLM resolution of ambiguous edges" / "LLM-assisted edge
    resolution" (the "Option A" label was an internal PR #36 design
    tag, meaningless to readers).

### Added / Refactored

- **Coupling-validation consistency + naming cleanup (PR #48).**
  Three related cleanups on the post-LLM coupling-validation
  surface:

  **(a) ADM1-scope spillover filter.**  PR #44 taught the
  *country* validator to drop partners the LLM placed in the
  spillover role (geography can't validate the framework's
  direct-vs-indirect distinction).  The *ADM1* validator
  (`_validate_adm1_pericoupling`) still did a pure 2-way
  geographic split, so a subnational region framed as spillover
  got hard-labeled PERICOUPLED/TELECOUPLED.  A new
  `_extract_adm1_with_roles` helper (ADM1 sibling of
  `_extract_countries_with_roles`, resolving via
  `resolve_adm1_code`) now lets the ADM1 validator drop
  spillover-roled regions before bucketing — the same fix at
  subnational scale.

  **(b) Supranational unions in the country validator.**
  `resolve_country_code("EU")` returns None (a union isn't a
  country), so a study framed as "Brazil → EU" silently dropped
  the Brazil↔EU relationship from the `COUPLING DATABASE
  VALIDATION` block even though the map renderer dissolves
  unions (PR #22/#23).  A new `_extract_unions_with_roles`
  helper detects EU / ASEAN / USMCA / NAFTA in both system
  entries and flow text (via `expand_supranational` +
  `supranational_display_name`), and the country validator now
  emits a union line.  A per-member adjacency check surfaces any
  genuinely-pericoupled member on its own line (rare — e.g. a
  focal country bordering a metropolitan EU member) and
  collapses the usual all-distant case to one
  `Brazil (BRA) ↔ European Union: TELECOUPLED` line.  Union
  members named individually (e.g. "EU" and "Germany" both
  present) are de-duplicated — the individual country line wins.
  Spillover-roled unions are filtered, same as spillover
  countries.  The per-partner verdict logic is factored into a
  shared closure so the country loop and the union expansion
  classify identically (respecting PR #44 v3.2's national-vs-
  subnational mode).

  **(c) Rename `_build_pericoupling_hint` → `_build_coupling_hint`.**
  The pre-LLM hint builder (`prompts/builder.py`) emits BOTH
  pericoupled and telecoupled per-pair lines, so the
  `pericoupling` name understated its scope (deferred since
  PR #43).  Pure mechanical rename of the private method + its
  call site + docstring cross-ref + 4 test call sites.  The
  LLM-facing `## PERICOUPLING DATABASE LOOKUP (REFERENCE)`
  heading and in-body prompt literals are intentionally left
  unchanged (no Stage-2 prompt change, no retrace needed).

  Tests added: 8 (3 ADM1-filter, 5 union).  Total: 1184 → 1192.

### Fixed

- **Stage-3 map extraction: retry + alert on non-JSON responses
  (PR #47).**  The structured map-extraction LLM call
  (`_extract_map_data_from_analysis`) occasionally received a
  prose summary instead of the requested JSON object — observed
  in ~1 of 13 live GPT-5.5 traces (the Jalisco `pr45_resolver`
  run).  When that happened, `_extract_json_object` returned
  `None`, the method returned `None`, and the map silently did
  not render — the run "succeeded" with no error surfaced and a
  misleading `map_notice` blaming "no resolvable focal country"
  (the analysis text *did* name a focal; the map step just
  couldn't parse the model's output).

  Two changes:
  - **Retry.**  The extractor now retries the call once on a
    format failure (call exception / unparseable / non-dict).
    The retry samples a fresh completion (GPT-5 models run at
    effective temperature 1.0 even when 0.0 is requested), so a
    single retry almost always recovers.  A valid-JSON-but-no-
    focal response is *not* retried — that is a content outcome
    a retry won't change.
  - **Alert.**  The previous silent `print()` calls are now
    `logger.warning()` (surfaced through standard logging), and
    when every attempt fails the method records
    `_last_map_extraction_error` so `result.map_notice` reports
    an accurate `extraction_format_error` reason instead of the
    misleading "no focal country" message.

  Net effect: the common transient slip self-heals via the
  retry; the rare double failure is now loud and correctly
  attributed instead of silent.  This makes adapter-level
  strict-output for Stage-3 unnecessary for current models
  (and avoids its supranational-shorthand / information-loss
  trade-offs).

  Tests added: 2 (retry-recovers, retry-exhausted-alerts).
  Total: 1182 → 1184.

### Added

- **Doc-capability drift CI guard (PR #46).**  PR #42 was a manual
  audit that uncovered ~15 places where the package's marketing-
  style capability lists in INTRODUCTION.md, MANUAL.md, and
  README.md had drifted out of sync with actually-shipped features
  (Gemini/Grok adapters, scholar export, quantitative indicators,
  `evidence_coverage_note`, …).  In each case the feature was
  implemented and tested; it just wasn't advertised anywhere a
  reader would look.  This PR adds three pytest cases in
  `tests/test_docs_capabilities.py` that compare the three docs'
  capability surfaces against a curated `EXPECTED_FEATURES`
  registry whose entries are each anchored to a real code check
  (a symbol in `__all__`, an importable submodule, a method on a
  class, or a function name in the source text).

  How it works:
  - `EXPECTED_FEATURES` is a list of `MarketingFeature` dataclass
    entries.  Each has a `keyword` (lenient substring, case-
    insensitive, hyphen ≡ space, split-word tolerance — so
    `"web search"` matches the `"Web-Search Backends"` heading),
    a `code_check` lambda (when False, the feature is treated as
    no longer required in docs — automatic teardown), and a
    `docs` set restricting which docs must mention it.
  - Three section extractors pull just the marketing-list regions
    out of INTRODUCTION §1, README "Core Capabilities", and
    MANUAL §12 "API Reference" (including all sub-tables —
    Core Classes, LLM Adapters, Web-Search Backends, Pericoupling
    Functions, Visualization Functions, Quantitative Indicator
    Functions, LLM-Assisted Helpers, Enums).
  - Three test cases fail with a list of missing keywords + the
    per-feature `note` (so the failure message names exactly what
    needs to be added and where).

  Bootstrap drift fixed in the same PR:
  - **README.md "Core Capabilities"**: added an "Automated map
    generation" bullet to the Qualitative LLM analysis subsection
    (`plot_focal_country_map`, `plot_analysis_map`,
    `plot_focal_adm1_map`) — map generation was a shipped
    capability not mentioned in README.
  - **MANUAL.md §12**: split the Pericoupling Functions table
    into "country level" and a new "ADM1 (Subnational)
    Pericoupling Functions" sub-table — 7 ADM1 functions
    (`lookup_adm1_pericoupling`, `is_adm1_pericoupled`,
    `get_adm1_neighbors`, `get_cross_border_neighbors`,
    `get_adm1_codes_for_country`, `get_adm1_info`,
    `get_adm1_country`, `resolve_adm1_code`) were silently absent
    from §12 despite being in `__all__`.
  - **MANUAL.md §12 Visualization Functions table**: added
    `plot_focal_adm1_map` (was exported in `__all__` but missing
    from the table).

  Going forward: a developer who ships a new feature without
  updating the relevant capability sections gets a build break
  with a message naming exactly the missing keyword.  This turns
  "did you remember to update the marketing docs?" from a
  reviewer's checklist item into a forcing function.

  Tests added: 3 (1179 → 1182).

### Fixed

- **ADM1 resolver robustness: detect Michoacán-class regions
  through possessive, unaccented, and hyphenated surface forms
  (PR #45).**  PR #44's `COUPLING DATABASE VALIDATION` block
  silently dropped Michoacán de Ocampo (MEX016) — Mexico's
  dominant avocado state — from a Jalisco-scope live trace,
  even though the LLM mentioned it ~95 times.  Root cause:
  the resolver and the text-extraction pipeline couldn't
  recover the canonical accented DB name (`Michoacán de
  Ocampo`) from the noisy surface forms the LLM actually
  produces.  Four targeted fixes:

  **(a) Possessive stripping** in `_clean_candidate_text` /
  `_resolve_candidate` (`core.py`) — drop trailing `'s` /
  `’s` (ASCII and curly apostrophe) so `Michoacán's avocado
  belt` cleans down to a resolvable token.

  **(b) Accent-folded resolver fallback** in
  `resolve_adm1_code` (`knowledge/adm1_pericoupling.py`) — new
  Strategy 3 builds a lazily-cached NFKD-folded index and
  retries direct + substring lookup against it.  Recovers
  `Michoacan`, `Michoacan de Ocampo`, `Yucatan`, `Nuevo Leon`,
  `Sao Paulo`, and any other unaccented form of an accented
  DB region globally.  Ambiguity is contained by reusing
  `_pick_best_candidate` (single ISO or matching country
  filter required).

  **(c) Accent-aware capitalized-word-group regex** (new
  module-level `_CAPITALIZED_WORD_GROUP_RE` constant in
  `core.py`).  The previous ASCII-only `[A-Z][a-z]+` truncated
  every accented region name at the first diacritic
  (`Michoacán` → `Michoac`, `Nuevo León` → `Nuevo Le`,
  `São Paulo` → `Paulo`), which broke the country-mention
  relevance guard in `_extract_mentioned_adm1_from_text` and
  the ADM1 detector in `_user_query_mentions_adm1`.  Replaced
  with Latin-1 Supplement-aware
  `[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+)*` at
  all four call sites.

  **(d) Extended chunk-splitter delimiters** in
  `_extract_mentioned_adm1_from_text` (`core.py`) — split also
  on `-`, `—`, and `/` so the LLM's compound forms like
  `Michoacán-Jalisco`, `Michoacán—labor`, and
  `Aguascalientes/Jalisco` each yield isolated tokens that the
  resolver can match.

  **(e) Surface LLM-mentioned ADM1 partners in the validator
  block.**  `_validate_adm1_pericoupling` already computed
  `peri_partners` / `tele_partners` from the LLM-mentioned
  ADM1 set, but only used them to drive the consistency
  `note` text — then discarded them.  The formatter buckets
  pairs from `pair_results`, so these partners never reached
  the COUPLING DATABASE VALIDATION block even when the
  resolver detected them.  Now the validator emits each
  partner as a `"focal ↔ partner: VERDICT"` line in
  `pair_results`, anchored on the focal ADM1 region (same
  convention PR #44 v3.2 established for the country
  validator).  Closes the loop: the LLM names `Michoacán`,
  the resolver finds it via A/B/C/D, and the validator now
  surfaces it as `Jalisco (MEX014) ↔ Michoacán de Ocampo
  (MEX016): PERICOUPLED` in the user-facing block.

  Tests added: 7 new resolver-fallback tests (unaccented
  Michoacán/Yucatán/Nuevo León/São Paulo, accented regression,
  country-filter ambiguity containment) + 1 extractor test
  (possessive + hyphenated + unaccented surface forms all
  produce MEX016 / MEX014) + 1 ADM1-validator emission test
  (Jalisco→Michoacán pair surfaces correctly).  Total: 1170
  → 1179.

### Added / Refactored

- **Coupling-DB surface improvements: single-country hint trigger
  + role-aware validator + clearer formatter blocks (PR #44).**
  This PR improves three related surfaces that all touch the
  coupling/pericoupling database:

  **(a) Pre-LLM hint — single-country queries now get neighbor
  context.**  Before, `_build_pericoupling_hint`
  (`prompts/builder.py`) only fired when the query mentioned ≥2
  countries (`if len(other_codes) < 2: return None`).  Single-
  country queries got no hint at all.  Now the gate is `< 1`:
  when exactly one country is named, the function enumerates
  the focal country's pericoupled neighbors (via
  `get_pericoupled_neighbors`) and injects them as REFERENCE
  context — e.g., a Mexico-only query surfaces Belize,
  Guatemala, and the United States as candidate partners the
  LLM may want to consider.  Returns None for island nations
  with zero pericoupled neighbors (Australia, etc.).  Reuses
  the same REFERENCE framing PR #43 introduced.

  **(b) Post-LLM validator — role-aware filtering.**
  Before, `_validate_country_pericoupling` (`core.py`)
  classified every receiving or spillover country at the
  country-adjacency scale, mixing framework-level spillover
  judgments into a geography-only block.  Live trace example:
  an avocado-focused Mexico query in which the LLM placed
  Chile and Peru in `parsed.systems["spillover"]` (competitor
  producers, indirect market effects) was getting them
  labeled TELECOUPLED in the validator output as if they were
  direct distant trade partners.  Now a new
  `_extract_countries_with_roles` helper walks `parsed.systems`
  per-role, and the validator **filters spillover-roled
  countries out of its block entirely** — geography alone
  can't validate the framework's TELECOUPLED-vs-SPILLOVER
  distinction (it depends on whether flows are direct or
  indirect), so the validator declines to opine on those
  pairs.  Spillover info still lives in
  `parsed.systems["spillover"]` for the framework systems
  analysis (§3–§4) and the map renderer.  Surviving pairs are
  classified PERICOUPLED (adjacent) or TELECOUPLED (distant)
  per the database.

  Role priority for the helper: sending > focal > receiving >
  spillover > adjacent.  `_extract_country_names` is
  preserved as a thin backward-compat wrapper that returns
  ISO codes via the new helper.

  **(c) Formatter — single flat block with grouped lists.**
  Before, the formatter emitted two separate validation
  blocks (`PERICOUPLING DATABASE VALIDATION — SUBNATIONAL
  (ADM1)` and `PERICOUPLING DATABASE VALIDATION —
  COUNTRY-LEVEL`).  Splitting by database scale obscured that
  a focal region's coupled partners can span both scales.
  Now: one unified `COUPLING DATABASE VALIDATION` heading
  with a flat layout —
  - `Focal System:` line (with optional `Core subnational
    regions:` sub-line for national-scope queries),
  - mode-aware grouped lists: `Pericoupled Countries:` /
    `Telecoupled Countries:` for national-scope queries;
    `Pericoupled Countries/Subnational Regions:` /
    `Telecoupled Countries/Subnational Regions:` for
    subnational-scope queries (where pairs can mix country
    and ADM1 partners),
  - single `Note:`.

  The intro paragraph also adapts to mode: national-scope
  queries get a country-only intro that explains the `Core
  subnational regions:` sub-line; subnational-scope queries
  get an intro covering both country-adjacency and
  ADM1-adjacency databases.

  Spillover-roled countries are filtered out of the validator
  block entirely (they remain in `parsed.systems["spillover"]`
  for the framework systems analysis above).  Geography alone
  can't validate framework-level spillover claims, so the
  validator declines to opine.

  Mode-aware dispatch: the validator now respects the user's
  query scope.  For national-scope queries (user named a
  country, no subnational region), the ADM1 sub-validator is
  SKIPPED to avoid surfacing the DB neighbours of an
  auto-picked focal state; the country validator instead
  populates a `core_subnational_regions` key listing the
  LLM-mentioned subnational regions inside the focal country.
  For subnational-scope queries, both validators run as
  before.  Reuses existing helpers: `_user_query_mentions_adm1`
  and `_extract_mentioned_adm1_from_text`.

  Heading rename PERICOUPLING → COUPLING because the unified
  block validates both pericoupled and telecoupled
  classifications.  Schema unchanged — both
  `pericoupling_info` and `country_pericoupling_info`
  `ParsedAnalysis` fields stay separate; the merge happens at
  render time only.

  **Region-scale adjacency in subnational mode (v3.2 Option A).**
  In subnational mode, foreign partner countries are now
  classified by the focal REGION's adjacency, not the focal
  COUNTRY's.  An interior focal state (e.g., Jalisco) borders
  no foreign country, so foreign partners are TELECOUPLED even
  though the focal COUNTRY (Mexico) borders the USA.  A border
  state (e.g., Chihuahua) keeps the adjacent foreign country
  PERICOUPLED.  Pairs are anchored on the focal region (e.g.
  `Jalisco (MEX014) ↔ United States (USA): TELECOUPLED`) so the
  verdict reads coherently under the `Focal System: Jalisco`
  header.  National mode is unchanged — pairs stay country-
  anchored and country-scale.  Uses the existing
  `get_cross_border_neighbors()` helper.

  Tests: 3 new builder tests (single-country / island-nation /
  no-country) + 3 validator tests
  (`test_validator_omits_spillover_country`,
  `test_validator_falls_back_to_geography_when_no_spillover_role`,
  `test_extract_countries_with_roles_priority`) + 2 v3 dispatch
  tests (`test_validator_skips_adm1_in_national_mode`,
  `test_validator_includes_core_subnational_regions_in_national_mode`)
  + 3 v3.2 region-scale tests
  (`test_validator_subnational_interior_region_telecouples_foreign_partner`,
  `test_validator_subnational_border_region_pericouples_foreign_partner`,
  `test_validator_national_mode_keeps_country_scale`).  Three
  pre-existing formatter tests updated for the flat v3 layout.
  Total: 1159 → 1170.

### Refactored

- **Harmonize country-level pericoupling-hint framing with the
  ADM1 hint (PR #43).**  Before: the country-level hint
  (`_build_pericoupling_hint` in `prompts/builder.py:302`) told
  the LLM the database was *"ground-truth adjacency
  relationships"*, while the ADM1 hint (modernized in PR #20)
  said *"adjacency alone is NOT evidence of pericoupling — find
  independent flow evidence"*.  Two parts of the same package
  silently disagreed on the framework's epistemology.  This PR
  rewrites the country-level hint to match the ADM1 hint's
  reference-only framing.

  Specific changes:
  - Section heading: `## PERICOUPLING DATABASE INFORMATION` →
    `## PERICOUPLING DATABASE LOOKUP (REFERENCE)`.  More
    accurate name since the function returns both pericoupled
    and telecoupled lines; "LOOKUP" is what the operation
    actually is, and "(REFERENCE)" parallels the ADM1 hint's
    "(REFERENCE ONLY)" tag.
  - Body: replaces *"Use these ground-truth adjacency
    relationships..."* with two-clause guidance covering both
    pericoupled bodies (*"database adjacency is a strong
    indicator but NOT proof — confirm with independent flow
    evidence"*) and telecoupled bodies (*"geographic distance
    is corroborating context but the classification still
    depends on whether actual cross-system flows exist"*).
  - Function docstring: rewritten to reflect that the function
    builds a country-pair CLASSIFICATION hint (pericoupled OR
    telecoupled), not just a pericoupling hint.

  Per-pair line format is unchanged (still emits "X and Y are
  **pericoupled/telecoupled**...").  Trigger conditions and
  mutual-exclusivity-with-ADM1-hint are unchanged.  No
  behavior change beyond what the LLM sees in the system
  prompt of the Stage-2 main analysis call.

  Tests updated: `test_system_prompt_uses_country_hint_when_no_adm1`
  assertion now expects "LOOKUP" instead of "INFORMATION";
  new test `test_country_hint_wording_is_reference_not_ground_truth`
  asserts the softer framing, mirroring the ADM1 framing test
  added in PR #20.

### Documentation

- **Rewrite INTRODUCTION §4.2 pre-LLM injection bullet list
  (PR #43).**  The user flagged that the *"Michigan and
  Indiana are pericoupled"* example was misleading — Michigan
  and Indiana trigger the ADM1 hint (which never says "X and
  Y are pericoupled" since PR #20), not the country hint.
  The four-bullet structure also obscured that the
  pericoupling/ADM1 bullets were mutually exclusive flavors of
  one mechanism, and trigger conditions for each injection
  weren't called out.  Rewrote as a nested-bullet list with:
  (a) corrected pericoupling-hint example using country pairs,
  (b) explicit nested structure for the two hint flavors,
  (c) trigger condition for every injection, (d) reflection of
  the new harmonized country-level framing.

- **Documentation completeness sweep (PR #42).**  A second-pass
  audit beyond PR #40 found ~15 additional issues — capability
  lists missing major feature families, architecture diagrams
  behind the times on new adapters, and a few stale values PR #40
  missed.  All fixed in one sweep.

  **Completeness fixes (capability lists were silently incomplete):**
  - INTRODUCTION §1 "Key capabilities": added entries for
    quantitative indicators, scholar export, LLM-assisted helpers,
    and `evidence_coverage_note`
  - INTRODUCTION §1 "What Users Get": same expansion
  - INTRODUCTION §3 main architecture diagram: "LLM Client" box
    now lists Gemini + Grok (was OpenAI / Anthropic / custom only)
  - INTRODUCTION §3 PR #35 indicators side-track diagram: LLM
    helpers box now lists all five helpers (was missing
    `classify_ambiguous_edges`)
  - INTRODUCTION §5 Step 3 "The output includes": added scholar
    export + `evidence_coverage_note` entries
  - MANUAL §3 "How the Package Works" diagram: LLM Provider box
    now lists all four adapters; Output box now lists scholar
    export and indicators sidecar
  - MANUAL §12 "Core Classes" table: added all four LLM adapter
    classes (OpenAIAdapter / AnthropicAdapter / GeminiAdapter /
    GrokAdapter), `LLMClient` protocol, and `RAGResult` (RAG-only
    mode) — readers consulting the "Core Classes" reference
    would otherwise miss the adapters entirely
  - MANUAL §12 "AnalysisResult exporters" expanded to
    "Properties + exporters": added `result.formatted`, `.parsed`,
    `.raw`, `.turn_number`, `.usage`, `.map` (structural properties
    used throughout examples)
  - README "Core Capabilities" Qualitative subsection: explicitly
    names Gemini and Grok as natively supported providers
    (previously only mentioned in install block and in passing)

  **Factual fixes (PR #40 missed):**
  - INTRODUCTION §4.3 + §7: `BAAI/bge-small-en-v1.5` → actual
    `BAAI/bge-base-en-v1.5` (the actual model the package ships;
    confirmed via `DEFAULT_EMBEDDING_MODEL` in `rag.py`)
  - INTRODUCTION §5 Step 7 + §4.10: Brazil-soybean example output
    `PFCI=0.36, TFCI=0.62` → actual `PFCI=0.25, TFCI=0.33` (PR #40
    fixed this in MANUAL §16 and README but missed both
    INTRODUCTION occurrences)

  **Consistency fixes (defaults drifted in examples):**
  - `web_search_max_results=5` in 4 code examples across
    INTRODUCTION / MANUAL / README → `web_search_max_results=10`
    (matches the documented default in MANUAL §14 table; the
    actual code default is 10 per PR #24)
  - `rag_top_k=10` in 5 code examples across INTRODUCTION /
    MANUAL / README → `rag_top_k=8` (matches actual code default)

  No code or behavior changes — docs only.

### Maintenance

- **Regenerate `paper_citation_counts.csv` against the rebuilt
  corpus + add reusable regeneration script (PR #41).**  The CSV
  was stale from before the corpus rebuild — 262 rows reflecting
  the pre-rebuild state with `oa_status` valued only as `OA` /
  `non-OA` (170 / 92), whereas the rebuilt corpus contains 420
  papers using a richer mixed strategy (296 OA full-text + 124
  truly closed-access papers with copyright-safe structured
  summaries; another 104 papers technically OA under gold / green
  / hybrid / bronze but using the same summary format for
  copyright safety).

  This PR regenerates the CSV from the current corpus state with
  the rule: `oa_status='non-OA'` if and only if the in-file
  header says `OA status: closed`; everything else is `OA`.  Final
  CSV: 420 rows, 296 OA / 124 non-OA, matching live in-corpus
  ground truth.

  Citation counts are preserved for the 163 papers that were
  already in the old CSV with a populated `cited_by` field; the
  remaining 257 rows have an empty `cited_by` until someone
  re-runs `scripts/check_oa_status.py` against Unpaywall.

  Added `scripts/regenerate_paper_metadata.py` (~150 LOC, one-off
  maintainer script) that documents the regeneration logic:
  preserve old metadata where possible, parse the in-corpus NOA
  header for new closed-access papers, and BibTeX-lookup for new
  OA-fulltext papers.  Future corpus rebuilds can re-run this
  script to refresh the CSV.

  No code or behavior changes; the CSV is not loaded at runtime
  by any `src/` module (it's a maintainer-facing audit artifact).

### Documentation

- **Documentation accuracy sweep (PR #40).**  A paragraph-by-
  paragraph audit of `INTRODUCTION.md` and `MANUAL.md` against
  current code/data surfaced ~15 mismatches; this PR fixes them
  all:
  - Stale paper counts: `262` (full-text) / `262` / `~297`
    (BibTeX) → actual `420` / `265`.  Live counts confirmed via
    `get_database_info()` and a `zipfile.ZipFile(Papers.zip)`
    namelist count.
  - Broken example model identifier: `model="gpt-5.2"` (does not
    exist in OpenAI's API) → `model="gpt-4o"` in 8 places across
    INTRODUCTION, MANUAL, and README.  Removed `gpt-5` from the
    "supported models" list for the same reason.
  - Misleading "embeddings + TF-IDF" notation in INTRODUCTION
    §3 architecture diagram → "embeddings or TF-IDF fallback"
    (the code does OR-with-graceful-degradation, not hybrid).
  - Stale test count: "429 tests" → "1158 tests" in INTRODUCTION
    §8.
  - `FlowCategory` enum in MANUAL §12 listed 5 values including
    a non-existent `FINANCIAL` → corrected to the actual 6 values
    (`CAPITAL`, `ENERGY`, `INFORMATION`, `MATTER`, `ORGANISMS`,
    `PEOPLE`).
  - `web_search_max_results` default documented as `5` → actual
    `10` (changed in PR #24 but never reflected in §14 table).
  - Brazil-soybean canonical example expected output: `PFCI=0.36,
    TFCI=0.62` → actual `PFCI=0.25, TFCI=0.33` (verified by
    running the example).  Fixed in both MANUAL §16 and README
    Quick Start.
  - `get_database_info()` example output: removed non-existent
    `'with_abstracts'` field; fixed `total_papers` (297→265) and
    `total_citations` (10051→7626).
  - Three stale `pip install metacoupling[X]` commands using
    the legacy package name → `metacouplingllm[X]`.
  - Two leftover `rag_mode="pre_retrieval"` references in
    `src/metacouplingllm/core.py` docstrings (lines ~1305, 1551)
    that PR #38 missed → rewritten without the deleted parameter.

  Added a "Call `get_database_info()` for live counts if the
  corpus drifts" hint to the INTRODUCTION §4.6 + §6 and MANUAL
  §9 sections so future drift is auditable.  No code or test
  changes besides the 2 docstring fixes.

### Refactored

- **Drop dead `include_citation_rules` parameter from
  `PromptBuilder.build_system_prompt` (PR #39).**  After PR #38
  removed `post_hoc` RAG mode, the single in-tree caller at
  `core.py:1485` always passed `True`.  The parameter and the
  `if include_citation_rules:` conditional in the builder are
  now gone; `CITATION_RULES_LAYER` is unconditionally injected.
  Backwards-compatible for callers that omitted the kwarg
  (default behavior was already always-on after PR #38).
  Callers that explicitly passed `include_citation_rules=True`
  must drop the kwarg or get a `TypeError`.  Three files touched:
  `prompts/builder.py` (drop param + conditional + docstring),
  `core.py` (drop kwarg from the one call site), `prompts/templates.py`
  (update the Layer 5b explanatory comment).

### Documentation

- **MANUAL §5 "How RAG citations work" expanded with concrete
  examples (PR #39).**  The post-PR-#38 single-mode paragraph
  was correct but thin.  The rewritten subsection adds: (a) a
  concrete `<retrieved_literature turn="k">` XML block showing
  what the LLM actually sees in the user message; (b) a short
  output snippet showing inline `[Tk:N]` and `[Tk:Wn]` markers
  plus the `SUPPORTING EVIDENCE` resolution block; (c) an
  explanation of what the `sanitize_turn_citations` function
  strips and why (out-of-range tokens, forward references,
  bare-legacy tokens) with the warning-log message users will
  see.  Existing intro paragraph, `refine()` merged-query
  paragraph, and turn-scoped callout preserved verbatim.

### Removed

- **Legacy `post_hoc` RAG mode and the public `annotate_citations`
  function (PR #38).**  The `post_hoc` mode generated the analysis
  blind to the corpus and then stamped `[Tk:N]` citations on by
  surface-level keyword overlap (>=3 shared tokens + >=20% overlap)
  -- a 1990s information-retrieval technique that catches
  paraphrases badly and gets fooled by topically-adjacent-but-
  irrelevant content.  The mode was internally labelled "legacy"
  in two `core.py` comments and carried a known unfixed
  limitation (post_hoc runs silently dropped RAG evidence from
  `result.to_markdown()` / `result.to_docx()` exports).
  `pre_retrieval` -- where the LLM sees the retrieved passages
  and cites them inline as it writes -- has always been the
  default and is now the only mode.

  **Breaking changes** (pre-1.0 cleanup; per the in-tree
  versioning rule):
  - `MetacouplingAssistant(..., rag_mode=...)` parameter removed.
    Callers passing `rag_mode=...` will get `TypeError:
    __init__() got an unexpected keyword argument 'rag_mode'`.
    No migration needed for callers who relied on the default --
    that path is unchanged.
  - `annotate_citations` is no longer exported from
    `metacouplingllm`.  `from metacouplingllm import
    annotate_citations` will raise `ImportError`.  The underlying
    function in `metacouplingllm/knowledge/rag.py` is also
    deleted.  Anyone relying on it can re-vendor from this PR's
    deletion diff.
  - Internal `_VALID_RAG_MODES` constant and the post-hoc-only
    `_citation_policy` helper are deleted.

  **Net diff**: ~ -1100 lines code/tests, ~ +30 lines docs.

  **Tests removed**: 8 `TestAnnotateCitations` cases in
  `test_rag.py`, 5 post_hoc-specific tests in
  `test_rag_pipeline.py` (incl. `TestPostHocBackwardCompat`),
  1 test in `test_structured_extraction.py`, and 2 parameter-
  validation tests (`test_default_rag_mode_is_pre_retrieval`,
  `test_invalid_rag_mode_raises`).  The `advisor_post_hoc`
  fixture in `conftest.py` is also removed.

### Documentation

- **Sweeping refresh of README.md, MANUAL.md, INTRODUCTION.md
  covering all 20 PRs shipped since PR #16 (PR #37).**  Until
  this PR the three user-facing doc files were frozen at roughly
  PR #16: indicator submodule, scholar export, LLM-assisted
  helpers, Anthropic / Gemini / Grok web-search backends,
  supranational handling, dual pericoupling, and the §7 Evidence
  Coverage note were all invisible to anyone reading the docs.

  - **README.md** — install extras refresh (`[indicators]`,
    `[export]`, `[anthropic]`, `[gemini]`, `[grok]`), two-track
    Quick Start (qualitative LLM analysis with scholar export +
    quantitative Brazil-soybean indicator one-liner), refreshed
    Core Capabilities pitch grouped by track, install name typo
    fix (`metacoupling` → `metacouplingllm`).
  - **MANUAL.md** — surgical edits to §1 (install extras +
    package name fix), §4 (web-search auto-wiring matrix), §7
    (`result.abstract`, `result.to_markdown`, `result.to_docx`,
    `evidence_coverage_note`), §11 (combining qualitative +
    quantitative analysis), §12 (API ref additions for
    exporters, adapters, web-search backends, indicator
    functions, LLM helpers), §13 (new ImportError entries for
    pandas / docx).  Four new sections appended: §14 Web Search
    & Web-Sourced Evidence, §15 Scholar Export, §16 Quantitative
    Indicators (with Brazil-soybean worked example), §17
    LLM-Assisted Indicator Helpers (with the end-to-end
    `define_study → check_inputs → classify → summarize →
    interpret → write_methods` workflow).  References renumbered
    to §18 and Shannon / Hirschman / Hannah-Kay / Laakso-Taagepera added.
  - **INTRODUCTION.md** — "Two complementary tracks" paragraph
    added to §1, indicators side-track diagram added to §3
    Architecture, §4.4 web-search section refreshed with native
    backend auto-wiring + evidence coverage + supranational
    handling, §4.8 LLM client abstraction refreshed with Gemini
    + Grok adapters, three new subsections §4.9 (Scholar
    Export), §4.10 (Quantitative Indicators), §4.11
    (LLM-Assisted Helpers), Step 7 added to §5 Operation
    Procedure with Brazil-soybean indicator one-liner, new §7
    "Deterministic-first for quantitative analysis" design
    principle added.

  **No code changes.**  Docs only.

- **Optional LLM-assisted helpers for the indicators submodule
  (`metacouplingllm.indicators.llm`).**  PR #35 shipped the
  deterministic indicator core; PR #36 adds five optional LLM
  helpers covering the workflow steps where natural-language
  judgment helps (study setup, data validation, ambiguous
  classification, interpretation, writing).  Each helper takes
  any existing `LLMClient` from `metacouplingllm.llm.client`
  (OpenAI / Anthropic / Gemini / Grok adapters) and returns a
  `(result, trace)` tuple per spec §15.4 reproducibility rule.

  **Five public helpers:**

  | Function | What it does |
  |---|---|
  | `define_study(description, *, llm_client)` | Natural-language description → structured study config dict (focal_system, flow_unit, intracoupling/peri/tele rules, required columns, warnings) |
  | `check_inputs(data_summary, sample_rows, *, llm_client)` | Validate user data: which indicator families can be computed, what's missing, unit / intracoupling-self-loop warnings |
  | `classify_ambiguous_edges(edges, study_config, *, llm_client)` | Classify edges deterministic rules couldn't resolve.  Returns DataFrame with `suggested_coupling_type` (`"I"` / `"P"` / `"T"` / `"unknown"`), `confidence`, `reason`, `needs_user_confirmation` |
  | `interpret_results(results, *, llm_client, audience)` | Plain-language interpretation of a computed indicator table.  Audience presets: `"academic"` / `"general"` / `"policy"` |
  | `write_methods(indicator_spec, *, llm_client)` | Manuscript-ready Methods text with formulas + standard citations (Shannon 1948, Hirschman 1945, Hannah & Kay 1977, Laakso & Taagepera 1979, Liu 2017) |

  **Option A integration with `classify_coupling()`:** the PR #35
  `classify_coupling()` gains three new kwargs (`llm_client`,
  `study_config`, `model`).  When `llm_client` is supplied AND
  the deterministic pass leaves some edges as `NaN`, the function
  automatically calls `classify_ambiguous_edges()` on just those
  rows and merges results back.  When the LLM returns `"unknown"`,
  the row stays `NaN` (per spec §16 item 3: the package never lets
  the LLM invent adjacency facts silently).  The LLM trace is
  surfaced via pandas `out.attrs["llm_classify_trace"]` so the
  function signature doesn't change.  **Backwards-compat:** omitting
  the new kwargs preserves PR #35 behaviour exactly; all 19 PR #35
  tests still pass without modification.

  **Strict structured JSON output** for the three helpers that
  return structured data (`define_study`, `check_inputs`,
  `classify_ambiguous_edges`).  Reuses the adapter-dispatch
  pattern from PR #28 (Anthropic) + PR #30 (Gemini / Grok) via a
  shared `_call_with_strict_json` private helper.  Each adapter
  gets its native strict-output mode:
  - OpenAI / Grok: `response_format = {"type": "json_schema", ...}`
  - Anthropic: `tools = [submit_tool]` + `tool_choice` (the same
    submit-tool pattern used by `extract_web_map_signals`)
  - Gemini: `response_schema` + `response_mime_type="application/json"`

  Falls back to `_extract_json_object` parsing when the strict
  path returns malformed output.  Raises `RuntimeError` only when
  both paths fail to produce a dict.

  **Reproducibility via `LLMTrace` dataclass** (per spec §15.4
  item 7): every helper returns an `LLMTrace` alongside the
  result, carrying `timestamp_utc` (ISO 8601 with Z suffix),
  `model`, `prompt_version` (e.g., `"define_study_v1"`),
  `system_prompt`, `user_prompt`, `raw_response`, and `usage`.
  Users save the trace however they like — the package doesn't
  make filesystem assumptions.

  **Guardrails per spec §15.4 baked into every prompt:**
  - LLM MUST NOT invent numerical flow values
  - LLM MUST NOT calculate final indicator values (deterministic
    code does that)
  - LLM MUST say "unknown" / surface gaps rather than guess
  - All output is structured JSON (no markdown fences, no prose
    commentary) for the three JSON-output helpers

  **No new required dependencies.**  Pandas remains optional under
  the existing `metacouplingllm[indicators]` extra from PR #35.

  **18 new tests** in `tests/test_indicators_llm.py`:
  - `TestDefineStudy` (3): structured output parsed; empty input
    rejected; unparseable response raises `RuntimeError`
  - `TestCheckInputs` (3): can-compute-all case; missing partner
    data blocks MFCI; self-loop intracoupling warning surfaced
  - `TestClassifyAmbiguousEdges` (4): high-confidence classification;
    `"unknown"` for insufficient info; multi-row batch;
    preserves input DataFrame index for downstream merge
  - `TestInterpretResults` (2): academic-audience system prompt
    selected; invalid audience raises `ValueError`
  - `TestWriteMethods` (1): output prose contains framework terms;
    `LLMTrace` returned
  - `TestClassifyCouplingIntegration` (3): `llm_client=None`
    preserves PR #35 behaviour; `llm_client=mock` resolves NaN
    edges and attaches trace via `attrs`; `"unknown"` LLM
    suggestion leaves the row as `NaN` (no silent fabrication)
  - `TestLLMTrace` (2): all fields populated; timestamp matches
    ISO 8601 Z-suffix format

  **Combined indicators suite: 37/37 pass** (19 PR #35 + 18 PR #36).

  **New private modules** factored out for testability:
  - `src/metacouplingllm/indicators/_schemas.py` — JSON schemas for
    the three structured-output helpers
  - `src/metacouplingllm/indicators/_prompts.py` — system + user
    prompt templates with `*_PROMPT_VERSION` constants so old
    `LLMTrace` records stay attributable when prompt wording
    evolves
  - `src/metacouplingllm/indicators/llm.py` — the five public
    helpers + `LLMTrace` + the two `_call_with_*` dispatch helpers

  **Out of scope** (deferred):
  - Async / batch / streaming LLM modes
  - `LLMTrace.to_json(path)` persistence helper (trivial follow-up)
  - Multi-turn refinement (e.g., "the LLM's classification looks
    wrong, ask it to reconsider")
  - CLI for the helpers
  - Vignette / sample-data integration showing the full
    `define_study → check_inputs → classify → summarize →
    interpret → write_methods` workflow end-to-end

- **Quantitative metacoupling indicators submodule
  (`metacouplingllm.indicators`).**  Three indicator families
  from the established metacoupling literature, implemented as
  deterministic Python functions (no LLM calls in the calculation
  path):

  1. **Metacoupled Flow Shares** (`compute_flow_shares`) -- IFS,
     PFS, TFS.  Relative size of intra-, peri-, and telecoupled
     flows, per Liu (2017) framework + spec §6.
  2. **Metacoupled Flow Evenness** (`compute_mfe`) -- normalised
     Shannon (1948) entropy across the three coupling-type shares.
     Uses the standard `0·ln(0) = 0` convention.  Returns 1 when
     shares are perfectly balanced, 0 when one type dominates.
  3. **Metacoupled Flow Concentration Index**
     (`compute_mfci`) -- normalised Herfindahl-Hirschman Index
     within each coupling type (Hirschman 1945; normalised per Hannah & Kay 1977), producing
     IFCI, PFCI, TFCI.  Returns 0 for perfectly distributed
     partners, 1 for single-partner concentration.

  Plus two utilities:

  - `classify_coupling(edges, focal_id, adjacency)` -- assigns
    I/P/T to each flow edge from a user-supplied adjacency table
    (no hardcoded geography per spec §4).  Self-loops classify
    as intracoupling without needing adjacency; cross-system
    edges require an adjacency DataFrame or raise `ValueError`.
  - `summarize_metacoupling()` -- one-shot combined indicator
    table per spec §12.5 with columns
    `[focal_system_id, *group_cols, F_I, F_P, F_T, F_total,
    IFS, PFS, TFS, MFE, IFCI, PFCI, TFCI, n_I, n_P, n_T,
    ENP_I, ENP_P, ENP_T]`.

  **Pandas is an OPTIONAL dependency.**  Base install
  (`pip install metacouplingllm`) stays lean (numpy + fastembed
  only).  Users opt in with
  `pip install metacouplingllm[indicators]`.  When pandas is
  missing, calling any indicator function raises an `ImportError`
  with the install command in the message.  The submodule itself
  imports cleanly without pandas thanks to lazy imports + a
  `TYPE_CHECKING` guard.

  **Design principles documented in
  `src/metacouplingllm/indicators/__init__.py`:**
  - Deterministic-first: indicator math never calls an LLM
  - Established statistics, not invented indices (Shannon entropy
    + normalised HHI sourced from Shannon 1948 / Hirschman 1945 /
    Hannah & Kay 1977; ENP per Laakso & Taagepera 1979)
  - User supplies adjacency: no hardcoded geography
  - **Intracoupling data is required**: when `F_I = 0` but other
    coupling types are non-zero, the package emits a
    `UserWarning` so users don't misread missing-data as
    "no intracoupling".  This is a deliberate guardrail per the
    PR #35 scope discussion.

  **Flow type vs coupling type are orthogonal dimensions.**  The
  Liu 2017 framework distinguishes flow TYPES (matter / capital /
  information / energy / people / organisms) from COUPLING TYPES
  (intra / peri / tele).  These are orthogonal: a flow can be
  `(matter, telecoupling)` or `(information, intracoupling)`.  The
  schema supports both: pass `group_cols=["flow_type"]` (or
  whatever you name the column) and all indicators compute
  per-(focal × flow_type) automatically via pandas groupby.  No
  special-case code; just documentation.

  **Edge cases handled per spec §8/§13:**
  - `F_total == 0`: shares = NaN + `UserWarning`
  - `F_ic == 0`: `MFCI = NaN` + `UserWarning`
  - `n_ic == 1`: `MFCI = 1` by convention + `UserWarning`
    (intracoupling self-loop case explicitly flagged via the
    spec §14.6 wording about needing internal subunits for
    meaningful intracoupling concentration)
  - Unrecognised `coupling_type` labels: dropped from totals +
    one-shot `UserWarning` listing how many edges were excluded
  - Negative or non-numeric `flow_value`: dropped + `UserWarning`

  **End-to-end Brazil-soybean example reproduced exactly** (spec
  §11): IFS=0.10, PFS=0.20, TFS=0.70, MFE≈0.730, TFCI≈0.617,
  ENP_T≈1.34.  Lives as `test_brazil_soybean_end_to_end` in the
  test suite.

  **19 new tests in `tests/test_indicators.py`** covering all
  7 worked test cases from spec §20 + the Brazil end-to-end +
  pandas-optional gating:
  - `TestFlowShares` (4): spec test 1, sum-to-one, zero-flow,
    multi-system batch
  - `TestMFE` (4): spec tests 2-4, `0·ln(0) = 0` convention
  - `TestMFCI` (4): spec tests 5-7, ENP = 1/HHI_raw companion
  - `TestClassifyCoupling` (4): self-loop intracoupling,
    adjacent → P, non-adjacent → T, missing adjacency raises
  - `TestSummarizeMetacoupling` (2): end-to-end + grouped-by-year
  - `TestPandasOptional` (1): ImportError message contains
    install hint when pandas is missing

  **Submodule layout** (`src/metacouplingllm/indicators/`):
  - `__init__.py` -- public API exports
  - `_math.py` -- shannon_entropy_normalised, normalised_hhi,
    raw_hhi (pure numpy, no pandas)
  - `core.py` -- compute_flow_shares, compute_mfe, compute_mfci,
    summarize_metacoupling
  - `classify.py` -- classify_coupling

  Access via `from metacouplingllm import indicators` then
  `indicators.compute_flow_shares(df, ...)`.  We deliberately do
  NOT re-export individual indicator functions to the top-level
  namespace -- keeps the top namespace focused on the LLM
  analysis API and signals that the quantitative side is a
  separate, opt-in part of the package.

  **PR #36 (planned)** will add five optional LLM-assisted
  helpers (`mc_llm_define_study`, `mc_llm_check_inputs`,
  `mc_llm_classify_ambiguous_edges`, `mc_llm_interpret_results`,
  `mc_llm_write_methods`) that reuse the existing
  `metacouplingllm.llm.client.LLMClient` adapters.  Guardrails
  per spec §15.4: LLM never invents numerical flow values;
  structured JSON for classifier + data-check responses;
  prompt/model/timestamp/response logged for reproducibility.

### Fixed

- **Parser-level fix for fragmented LLM output patterns.**  PR #33
  shipped a defensive renderer-side workaround for two real bugs in
  `llm/parser.py` that left scholar docx exports unreadable.  PR #34
  fixes the parser itself so the broken intermediate shape never
  reaches the export layer.  PR #33's defensive helpers
  (`_merge_fragmented_flows`, `_split_collapsed_causes_effects`)
  become idempotent no-ops on the now-clean parser output and can
  be removed in a follow-up cleanup PR.

  **Two coordinated changes in `src/metacouplingllm/llm/parser.py`:**

  1. **New `_merge_fragmented_flow_entries()` helper** runs as a
     post-processing pass at the end of `_parse_flows()`.  The LLM
     sometimes emits each logical flow as 3 lines wrapped in
     top-level bullets:

     ```
     - Matter Flow
       - Direction: Orchards -> Packinghouses
       - Description: Avocados moved locally [T1:W3].
     ```

     Without the merge, the parser produced 3 separate flow dicts
     per logical flow (one header with `{category: matter,
     description: "Matter Flow"}`, then direction-only and
     description-only dicts with no category).  The merge
     recognises canonical-category header dicts (description
     matches the `"{Category} Flow"` placeholder OR no direction
     at all) and merges subsequent uncategorised entries into them
     until the next canonical header.  Idempotent: well-formed
     flows pass through unchanged.

  2. **`_extract_categorized_bullets()` now recognises plain-text
     category names** as section dividers, not just bold headings.
     The LLM sometimes emits unbold category names:

     ```
     General:
     - Economic
     - Strong U.S. demand and price incentives.
     - Political / Institutional
     - Phytosanitary requirements from SENASICA.
     - Hydrological
     - Local water availability conditioning yields.
     ```

     Previously the parser collapsed every cause/effect under one
     `"general"` key, with real category names ending up as
     siblings of the actual content under that key.  Now a bullet
     whose entire text matches a known Liu framework category name
     (looked up via the existing `_CAUSE_EFFECT_CATEGORY_ALIASES`
     table — including short forms like "Political" or "Cultural")
     is treated as a section divider, splitting subsequent items
     into proper per-category buckets.  Existing bold-heading
     format is unchanged.

  Both fixes are **strictly additive**: existing parser tests
  (53 cases across `TestMultilineFlows`, `TestNumberedFlows`,
  `TestNestedSystems`, `TestParseAnalysis`, `TestParsedAnalysis`,
  `TestGPT51SystemParsing`) all pass without modification.

  9 new tests in `tests/test_parser.py`:
  - `TestParseFragmentedFlows` (4): fragmented-block merge into one
    flow per logical entry, idempotence on clean input, orphan
    sub-entry without header, empty input
  - `TestParseUnboldCauseEffectCategories` (5): plain-text category
    split into real buckets, bold-heading backward compatibility,
    short-form alias normalisation ("Political" → "political /
    institutional"), non-category bullets stay as content items,
    fallback "general" bucket kept when no inline categories

  **Local: 62/62 parser tests pass** (53 prior + 9 new).

  See PR #33 for the original scholar-review issue and the
  defensive renderer-side workaround.

- **Defensive renderer fix for fragmented parser output in
  Markdown / Word exports.**  Scholar opened the PR #32 live
  trace docx and the structure of §2.2 Flows and §2.4 Causes /
  §2.5 Effects was unreadable.  Root cause turned out to be in
  `llm/parser.py` (not the renderer):

  - **Flows fragmented into 3 entries per logical flow** — the
    LLM emits each flow as a 3-line block (category header,
    direction, description) but the parser stored each line as
    its own dict.  PR #32's per-category grouping then put the
    orphan "Matter flow" / "Capital flow" placeholders in
    canonical groups (1 item each) and dumped all 12 real
    flow descriptions into a §2.2.7 Unspecified mega-list.
  - **Causes / Effects collapsed under one "General" key** —
    the LLM emits a 2-level hierarchy (`General: → Economic
    → Strong U.S. demand...`) but the parser flattened to
    `{"General": ["Economic", "Strong U.S. demand...", ...]}`,
    losing the nested structure.  The real category names
    (Economic, Political / Institutional, Hydrological, …)
    ended up as siblings of the actual cause prose.

  Per the parser-fix-deferred decision, PR #33 ships a
  **defensive renderer fix** (workarounds in
  `output/export.py::_build_sections`) so scholars get a
  usable docx today.  PR #34 will fix the parser properly,
  at which point these helpers become no-ops and can be
  removed.  Both helpers are **idempotent**: clean parser
  output passes through unchanged.

  Two new helpers in `src/metacouplingllm/output/export.py`:

  1. **`_merge_fragmented_flows(flows)`** — walks the flows
     list and stitches header-direction-description triples
     back into single logical flow dicts.  A flow is a
     "header" when its category is in
     `_CANONICAL_FLOW_CATEGORY_ORDER` AND it has no real
     direction OR its description matches the
     `"{Category} flow"` placeholder.  Subsequent
     unspecified-category flows get their direction +
     description merged into the current header until the
     next canonical header.
  2. **`_split_collapsed_causes_effects(items_dict)`** —
     detects the single-key dict pattern (commonly
     `"General"`) and splits items by inline Liu framework
     category names sourced from `prompts/templates.py`
     (Economic, Political / Institutional, Ecological /
     Biological, Technological / Infrastructural, Cultural /
     Social / Demographic, Hydrological, Climatic /
     Atmospheric, Geological / Geomorphological).  Safety
     belt: requires ≥2 inline category names to trigger, so a
     legitimate single-category dict that happens to contain
     one Liu category word passes through unchanged.

  Also fixed two smaller render-side issues spotted during the
  same scholar review:

  - **§1 Coupling Classification in docx** now renders as
    List Bullet paragraphs when the LLM emits `- Intracoupling
    ... \n- Pericoupling ... \n- Telecoupling ...` (was one
    Normal-paragraph block in docx).  Markdown was already
    fine.
  - **§N.1 Systems role lines** (`Focal: ...`, `Sending: ...`,
    `Receiving: ...`) promoted to Heading 3 subsections
    (§N.1.K), parallel to the §N.2.K Flows / §N.4.K Causes
    treatment.  Each system now shows up in Word's navigation
    pane.

  15 new tests in `tests/test_output.py`:
  - `TestMergeFragmentedFlows` (5 cases): 3-entry merge, multi-
    category merge, idempotence on clean input, empty input,
    orphan sub-flow without header
  - `TestSplitCollapsedCausesEffects` (4 cases): General →
    real-categories split, idempotence on multi-key input,
    safety belt when <2 inline categories, empty input
  - `TestBrokenParserResultRendering` (4 cases): end-to-end
    Markdown rendering against a new `broken_parser_result`
    fixture modeling the real Mexico avocado trace's parser
    output — verifies the symptoms the scholar reported are
    gone (real flow content under each canonical category, no
    placeholder-only items, no §2.2.7 Unspecified mega-list,
    Causes split into real categories)
  - `TestDocxClassificationBullets` (2 cases): docx multi-
    bullet split + single-paragraph fallback

  Verified end-to-end via live OpenAI GPT-5 retrace.

### Changed

- **Polish rendering of Markdown / Word exports for scholar
  review.**  After PR #31 shipped the export feature, scholar
  spot-check of the live trace docx surfaced four concrete
  readability gaps.  This PR polishes them.

  1. **Title uses the user's original query.**  Was
     `# Metacoupling Analysis — Case: - Intracoupling — present.
     Within Jalisco's coupled human–natural system, avocad…` (the
     first 80 chars of `coupling_classification`, which often
     starts with bullet markers and reads like garbage).  Now
     `# Metacoupling Analysis: {user_query}` so the document
     describes itself when filed away.  `_build_result()` attaches
     `result._original_query_for_export` (mirroring the existing
     `_web_sources_for_export` / `_rag_hits_for_export` private-
     attribute pattern); the renderers prefer it over the old
     `{focal}: {topic}` heuristic, which stays as a fallback for
     test code that builds `AnalysisResult` outside the
     `analyze()` pipeline.

  2. **Sub-field labels are bolded** in both §N.1 Systems
     (`Human subsystem`, `Natural subsystem`, `Geographic scope`,
     `Description`) and §N.3 Agents (level prefix:
     `Individuals / Households`, `Firms / Traders / Corporations`,
     etc.).  Was italic — too weak for scholars scanning a long
     document.  In docx, label runs use `bold=True`; in Markdown,
     `*Label*` → `**Label**`.

  3. **§N.2 Flows grouped into per-category subsections.**  Was
     one flat numbered list 1.-15. across all 6 categories,
     making category boundaries invisible.  Now Flows are split
     by canonical Liu 2017 category order
     (`matter, capital, information, energy, people, organisms`,
     unknowns last) into `### N.2.K {Category}` (Markdown) /
     Heading 3 (Word) subsections.  Numbering restarts inside
     each subsection.  New `_group_flows_by_category()` helper
     shared by both renderers.

  4. **§N.4 Causes / §N.5 Effects categories rendered as
     separate subsections.**  In docx the old code rendered
     each category as one paragraph
     `Category: item1; item2; item3` with semicolon-separated
     items; with 4-6 categories per CouplingSection scholars
     saw a wall of semicolons.  Now each category becomes its
     own Heading 3 (`### N.4.K {Category}` / `### N.5.K
     {Category}`) followed by one bullet per item.  Markdown
     also moves to nested `####` subsections for visual
     consistency with the new Flows treatment.

  No new LLM calls, no schema changes, no new dependencies.
  Categories within Causes / Effects preserve LLM emission
  order (Python 3.7+ dict insertion order).

  12 new tests in `tests/test_output.py` covering:
  - Title uses original query when attached; falls back to the
    `{focal}: {topic}` heuristic otherwise
  - Systems sub-field labels are bold (Markdown `**…**` + docx
    bold runs)
  - Agents level labels are bold
  - Flows grouped by canonical category order (Matter, Capital,
    Information, …) with `#### N.2.K` Markdown subsections / docx
    Heading 3
  - Flows preserves canonical order even when LLM emits
    categories out of order
  - Causes / Effects rendered as per-category subsections with
    bullets per item (not jammed into one paragraph)

  Existing `minimal_result` fixture extended to cover the new
  paths (added agents, causes, effects entries +
  `_original_query_for_export`).

  Verified end-to-end via live OpenAI GPT-5 retrace.

- **Scholar-friendly output: `result.abstract` + `result.to_markdown()`
  + `result.to_docx()`.**  The package's analysis output was rich
  (a `result.formatted` text + a `result.map` matplotlib Figure) but
  not in a form scholars could use directly when writing a paper.
  Three additions on `AnalysisResult`:

  1. **`result.abstract: str`** -- a 150-250 word, single-paragraph
     summary suitable for a paper introduction or grant proposal.
     Generated by one small extra LLM call in `_build_result()` after
     the main analysis + map data + RAG / web evidence assembly are
     complete, using the assembled `formatted` text as input.  New
     `ABSTRACT_GENERATION_SYSTEM` / `ABSTRACT_GENERATION_USER` prompts
     in `prompts/templates.py` ask for formal academic prose covering
     focal system → coupling-type classification → key flows /
     destinations → headline finding.  Non-fatal on LLM failure
     (field left as empty string so callers that don't read
     `.abstract` are unaffected).

  2. **`result.to_markdown(path=None) -> str`** -- renders the
     analysis as scholar-friendly Markdown with `#` / `##` headings
     for §1-§7, a Markdown table for flows
     (Category / Source / Target / Bidirectional / Description), a
     Web Sources list with `[W1]` / `[W2]` IDs matching the existing
     citation markers in the prose, and an embedded `![map](...)`
     reference when `path=` is given (so the map PNG gets saved
     alongside the .md file).  Zero new dependencies.

  3. **`result.to_docx(path=None) -> Path`** -- renders the same
     content as a Word document via `python-docx`.  Word tables for
     flows + web sources, embedded map figure via `BytesIO`,
     Heading 1 / Heading 2 styles.  Returns the `pathlib.Path`
     written.  `python-docx` is an OPTIONAL dependency under the
     new `[project.optional-dependencies].export` extra -- install
     with `pip install metacouplingllm[export]`.  Raises a clear
     `ImportError` with install instructions when the dep is missing.

  Both renderers share an internal `_build_sections(result) -> dict`
  intermediate (in `output/export.py`) that pulls the structured
  pieces out of `result.parsed`
  (`ParsedAnalysis.coupling_classification`, `.intracoupling` /
  `.pericoupling` / `.telecoupling` `CouplingSection` objects,
  `.cross_coupling_interactions`, `.research_gaps`,
  `.evidence_coverage_note`) and `result.parsed.map_data["flows"]`
  (Stage-3 structured output).  The intermediate is internal-only --
  not exposed as `result.sections` per the PR scope discussion
  ("most extra work is not necessary"); scholars consume the
  rendered output, not the dict.  Flows fall back to walking
  `CouplingSection.flows` prose entries when `map_data` is absent.
  Web sources are pulled from `_last_web_results` via a private
  `result._web_sources_for_export` attribute that `_build_result()`
  attaches when the pipeline ran web search.

  The exporters also render a **"Evidence from Literature"** section
  when the pipeline ran with an RAG engine in `pre_retrieval` mode:
  `_build_result()` attaches `result._rag_hits_for_export` (a list
  of `RetrievalResult` objects) the same way it attaches the web
  sources.  Markdown renders one `### [Tk:N]` subheading per hit
  with the paper title, an italic author / year line, the section
  heading, and the excerpt as a blockquote.  Word renders the same
  shape with Heading 2 + italic citation + Quote-style paragraph.
  Excerpts truncated at 600 chars for readability.  Known
  limitation: `post_hoc` RAG mode retrieves AFTER the LLM call and
  writes evidence directly to `formatted` without keeping the hits
  in an attribute, so post_hoc exports won't show the RAG section
  today.

  **Out of scope per the PR scope discussion** -- deliberately
  deferred to keep the change small:
  - Map auto-caption generation
  - Reproducibility metadata (model, date, web-search backend, etc.)
  - Bibliography / proper citation formatting beyond the existing
    `[W1]` markers
  - CSV / JSON data appendices
  - Mutable `result.sections` + `rerender()` round-trip workflow
  - LaTeX / HTML exports
  - Promoting the internal `_build_sections` to a public API

  Verified end-to-end via live OpenAI GPT-5 trace on a Mexico
  avocado exports query with the existing Papers/ corpus
  (262 markdown files indexed, 8 RAG passages retrieved per turn);
  the resulting docx surfaces both Web Sources and Evidence from
  Literature sections with proper headings and excerpts.

  32 new tests in `tests/test_output.py` (`TestAbstractField`,
  `TestBuildSections`, `TestRenderMarkdown`, `TestRenderDocx`)
  covering field defaults, section extraction, table rendering,
  file write, method delegation, headings / tables in the
  produced Word document, RAG hit shape (turn-scoped IDs, 600-char
  excerpt cap), and the new "Evidence from Literature" section in
  both Markdown and docx outputs.  Tests for the docx path skip
  automatically when `python-docx` isn't installed.

- **Stage-1 strict-output dispatch for Gemini and Grok in
  `extract_web_map_signals`.**  After PR #29 brought the
  `GeminiWebSearchBackend` and `GrokWebSearchBackend` themselves
  to parity with the OpenAI/Anthropic web-search templates,
  Stage-1 (the structured-extraction call in `websearch.py`
  that converts raw web results into typed map signals) was
  still only dispatching strict-output kwargs to OpenAI
  (`response_format=json_schema`, PR #17/#21) and Anthropic
  (`submit_web_map_signals` tool + `tool_choice` forcing,
  PR #28).  `GeminiAdapter` and `GrokAdapter` fell through to
  the prompt-based JSON path, leaving `_extract_json_object` to
  do best-effort recovery from whatever free text the model
  emitted.  This was wasted capability -- both APIs natively
  support strict JSON output, and when the prompt-based path
  failed (markdown-fenced JSON, prose preamble, mid-call
  truncation), Stage-1 returned `None` and Stage-3 had no
  signals to build the map from.

  Two coordinated changes:

  1. **`GrokAdapter.chat()` -- whitelist + `**kwargs` pattern**
     mirroring `AnthropicAdapter` (PR #28).  New
     `_ALLOWED_FORWARDED_KWARGS = frozenset({"response_format"})`;
     `chat()` accepts `**kwargs` and raises `TypeError` on
     anything outside the whitelist so typos surface at the
     call site rather than being silently dropped by the
     underlying OpenAI SDK passthrough.  Whitelisted kwargs are
     merged into the request dict before
     `client.chat.completions.create(**request_kwargs)`.
  2. **`GeminiAdapter.chat()` -- named-parameter pattern**
     mirroring `OpenAIAdapter`.  Two new optional kwargs --
     `response_schema: dict | None = None` and
     `response_mime_type: str | None = None` -- that always
     travel as a pair in practice.  Both are merged into the
     `config=` dict the adapter already builds before
     `client.models.generate_content(config=config)`.  When
     either is `None`, the corresponding key is omitted from
     the config (Gemini's SDK would reject
     `response_schema=None`).

  The Stage-1 dispatch in
  `extract_web_map_signals` (`websearch.py:2627-2680`) gains
  two new `elif` branches in the existing `isinstance` chain:

  - **Gemini**: `chat_kwargs["response_schema"] =
    _WEB_MAP_SIGNALS_SCHEMA` and
    `chat_kwargs["response_mime_type"] = "application/json"`.
    The schema is verified compatible with Gemini's
    `response_schema` subset (no `oneOf`/`anyOf`/`allOf`, uses
    `{"type": ["string", "null"]}` nullable syntax which
    Gemini accepts).
  - **Grok**: `chat_kwargs["response_format"] = {"type":
    "json_schema", "json_schema": {"name": "web_map_signals",
    "strict": True, "schema": _WEB_MAP_SIGNALS_SCHEMA}}` --
    same shape as the existing OpenAI dispatch.

  **No response-parsing changes needed.**  Both strict modes
  return the structured JSON as text in `response.content`, so
  the existing `_extract_json_object(response.content)` path
  recovers it identically to the OpenAI strict-text path.  The
  fallback path also runs unconditionally after the strict path
  for refusal / malformed-output resilience -- mirroring
  PR #28's Anthropic dispatch design.

  **Mixed adapter pattern, per user choice**: whitelist for
  Grok (Grok runs on the OpenAI SDK which passes arbitrary
  kwargs through, so a whitelist is the right typo safety
  belt), named-parameter for Gemini (the paired strict kwargs
  fit the config-dict assembly pattern already in
  `GeminiAdapter.chat()`).

  **Out of scope** for this PR, all deferred to separate
  follow-ups:
  - **Stage-2 (main framework analysis) and Stage-3
    (`_extract_map_data_from_analysis`)** still use the
    prompt-based JSON path for all four adapters.  Stage-3
    promotion has real trade-offs -- refusal risk on
    `required: [bidirectional]`, supranational-shorthand
    (`'European Union'` / `'EU'` etc.) vs strict enum
    tension, schema lowest-common-denominator across four
    backends (Gemini's `response_schema` doesn't support
    `oneOf`/`anyOf`), ~15-20 existing `test_core.py` tests
    to update.  Stage-2 promotion is a wrong-tool issue --
    its output is structured prose parsed by `ParsedAnalysis`
    heuristics, not JSON.
  - **Harmonising `OpenAIAdapter` to the whitelist pattern**
    (would be a minor breaking change if any caller passes
    `response_format=` positionally).

  11 new tests in `tests/test_gemini_grok_support.py` (4
  Gemini + 3 Grok in `TestGeminiAdapter` / `TestGrokAdapter`)
  + `tests/test_websearch.py` (2 Gemini dispatch + 2 Grok
  dispatch in `TestStructuredWebMapSignals`).  The Grok
  adapter class includes a critical regression guard
  `test_chat_raises_typeerror_on_unknown_kwarg` that locks
  in the typo-safety property.

  Live trace validation deferred until user provides
  `GEMINI_API_KEY` / `XAI_API_KEY` (same deferral as PR #29).

- **Gemini 3.1 Pro + Grok 4.3 web-search backend parity.**  After
  PR #28 brought `AnthropicWebSearchBackend` level with the OpenAI
  template (PRs #17 / #18 / #21 / #24), the two remaining
  backends were still on the pre-PR #18 baseline (3-line minimal
  prompt, no blocklist, no strict structured output, no token
  scaling).  On top of that, `GrokWebSearchBackend` was BROKEN
  in production: the prior code called `chat.completions.create`
  with a `search_parameters` body, which xAI started returning
  HTTP 410 Gone for on 2026-01-12 (deprecation of the legacy
  Live Search API).  Every Grok web-search call against the
  live xAI API failed until this PR.  Bundled into one PR per
  the user request; the two streams share the same parity
  template but differ in API mechanics.

  **Stream A -- `GeminiWebSearchBackend` rewrite**
  (`src/metacouplingllm/knowledge/websearch.py`):

  1. **Default model** bumped from `gemini-2.5-flash` to
     `gemini-3.1-pro-preview` per user request ("latest Gemini
     3.1 pro").  Per stored memory preference (cost is not a
     constraint; optimise for quality), Pro is preferred over
     Flash.  The earlier `gemini-3-pro-preview` was discontinued
     2026-03-09 and now redirects to 3.1 Pro per Google's
     official changelog, so 3.1 Pro is the safe default.
     Switch to `gemini-3.1-pro` (no `-preview` suffix) when GA
     lands.
  2. **Rich prompt template** copying OpenAI PR #18 verbatim:
     "web research collector" role, DO-NOTs for prose / off-topic
     answering, 6 source-selection rules, 5 grounding rules, and
     a 200-400 word `model_summary` requirement.  Closing
     instruction adapted to Gemini's native combined
     grounding + structured output (no submit_results dance like
     Anthropic).
  3. **Strict structured output via native combined config**:
     `tools=[{"google_search": {}}]` plus
     `response_mime_type="application/json"` and
     `response_schema=_OPENAI_WEB_SEARCH_RESULTS_SCHEMA` in one
     call.  Gemini 3.x supports schema + grounding in a single
     request (per the structured-output docs at
     `https://ai.google.dev/gemini-api/docs/structured-output`),
     so we re-use the same schema OpenAI uses and downstream
     `_normalise_backend_results` consumes both identically.
  4. **`thinking_config={"thinking_level": "high"}`** per user
     memory preference.  Gemini 3.1 Pro forces extended thinking
     ON regardless of caller config; this parameter controls
     the budget (`minimal` | `low` | `medium` | `high`).
  5. **Default `blocked_domains`** = `["reddit.com",
     "quora.com", "pinterest.com"]` (mirrors OpenAI PR #18 and
     Anthropic PR #28).  Applied as a post-hoc client-side
     filter via the new `_apply_domain_filters` method: Gemini's
     `google_search` tool does NOT expose server-side domain
     filtering, so we filter the structured response after the
     fact as a parity belt against the other two backends.
     Documented as a known parity gap in the docstring.
  6. **`max_output_tokens` scaling**: dataclass default bumped
     8192 → 12000 (matches OpenAI PR #24 and Anthropic PR #28);
     per-call computes `min(max(self.max_tokens,
     max_results * 1000), 64000)`.  The 64000 cap is Gemini 3.1
     Pro's hard output ceiling.
  7. **Silent-fallback warning** when the structured response is
     empty / malformed; backend then falls through to
     `_extract_gemini_grounding_results` (title + url only, no
     `model_summary`) so the call still returns something useful
     but the failure mode never goes silent.  Mirror of
     OpenAI PR #24 and Anthropic PR #28 diagnostics.

  **Stream B -- `GrokWebSearchBackend` MAJOR rewrite**
  (same file):

  1. **Endpoint migration**: `client.chat.completions.create(...)`
     → `client.responses.create(...)`.  xAI returned HTTP 410
     Gone for the prior endpoint since 2026-01-12; this was a
     production bug, not just a deprecation warning.  Still uses
     the OpenAI SDK with
     `base_url="https://api.x.ai/v1"` (no dedicated xAI SDK).
  2. **Default model** bumped from `grok-3` to `grok-4.3` per
     user request.
  3. **Dropped deprecated dataclass fields**: `search_mode`,
     `max_search_results`, `sources` (parameters of the legacy
     Live Search API, gone with the endpoint migration).
  4. **New built-in `web_search` tool spec**:
     `{"type": "web_search", "excluded_domains": [...],
     "enable_image_understanding": False}`.  xAI's `/responses`
     endpoint runs the search loop server-side and returns one
     final assistant message; no separate `tool_result` blocks
     are surfaced to the client.
  5. **Rich prompt template** copying OpenAI PR #18 verbatim,
     adapted with stronger language: `**REQUIRED**: you MUST
     use the web_search tool to gather sources; do not answer
     from training data.`  xAI's `/responses` endpoint does NOT
     expose a `tool_choice="required"` analogue (documented as
     a known parity gap), so prompt language is the only lever
     for forcing tool use.
  6. **Strict json_schema `response_format`** combined with the
     `web_search` tool (per
     `https://docs.x.ai/docs/guides/structured-outputs`).  Uses
     a new module-level constant
     `_GROK_WEB_SEARCH_RESULTS_SCHEMA` that mirrors the OpenAI
     schema PLUS a required `evidence_urls: string[]` field per
     result -- because xAI doesn't return separate tool_result
     blocks, citations must live inside the structured response
     itself.  `_normalise_backend_results` ignores the extra
     field gracefully.
  7. **New `reasoning_effort="high"`** field per user memory
     preference (`none | low | medium | high`; applies to Grok
     4.3).  **New `max_turns=5`** field (xAI's "balanced"
     deep-search cap; 1-2 quick / 3-5 balanced / 10+ deep).
     **New `enable_image_understanding=False`** field (default
     off for speed; text-only).
  8. **Default `excluded_domains`** = `["reddit.com",
     "quora.com", "pinterest.com"]` (mirrors OpenAI PR #18).
     xAI's API caps each domain list at 5 entries; the
     3-entry default fits comfortably, and the backend silently
     truncates to 5 if more are passed.  New constant
     `_MAX_DOMAIN_LIST_SIZE = 5` documents the limit.
  9. **`max_output_tokens` scaling**: dataclass default bumped
     8192 → 12000 (matches OpenAI PR #24, Anthropic PR #28,
     Gemini Stream A above); per-call computes
     `max(self.max_tokens, max_results * 1000)`.  Grok 4.3 has
     no documented hard ceiling.
  10. **Two-variant silent-fallback warning** distinguishing
      "web_search NOT invoked (model answered from training
      data; strengthen prompt)" from "web_search ran but
      structured output was empty / malformed".  Reads
      `response.server_side_tool_usage.web_search_count` to tell
      the two cases apart, then falls through to
      `_extract_grok_citation_results` if older xAI clients
      still surface a `citations` field.

  **Breaking changes for direct consumers** of either backend:
  - `GeminiWebSearchBackend(model=...)` default changed from
    `gemini-2.5-flash` to `gemini-3.1-pro-preview`.  Pin
    `model="gemini-2.5-flash"` explicitly if you need the
    cheaper / faster model.
  - `GrokWebSearchBackend(model=...)` default changed from
    `grok-3` to `grok-4.3`.  Pin `model="grok-3"` explicitly
    if you need it (though `chat.completions` Live Search is
    gone regardless, so most callers are effectively forced
    onto 4.3 + `/responses`).
  - Both backends now default to the
    `["reddit.com", "quora.com", "pinterest.com"]` blocklist.
    Pass an empty list to restore the prior unfiltered
    behaviour.
  - `GrokWebSearchBackend` dataclass fields `search_mode`,
    `max_search_results`, and `sources` are GONE.  Callers
    using them will get a `TypeError` at construction.

  **Live trace validation deferred** until the user provides
  `GEMINI_API_KEY` / `XAI_API_KEY` per their message ("I will
  attach related api when you finish this revision").  The
  PR #28 diagnostic pattern (`scripts/diagnose_anthropic_web_search.py`)
  can be adapted as `scripts/diagnose_gemini_web_search.py` /
  `scripts/diagnose_grok_web_search.py` for live bisecting
  when keys arrive.

  26 new tests in `TestGeminiWebSearchBackend` (12 cases) and
  `TestGrokWebSearchBackend` (14 cases) covering each axis
  above.  The Grok class includes a critical regression guard
  -- `test_search_uses_responses_endpoint_not_chat_completions`
  -- that uses a `_ChatCompletionsExploder` stub which raises
  `AssertionError` if the old endpoint is touched.

  Also deleted the 4 pre-existing
  `TestGrokWebSearchBackend` tests in
  `tests/test_gemini_grok_support.py` because they asserted
  parameters of the gone Live Search API (`extra_body`,
  `search_parameters.mode`, `search_parameters.max_search_results`,
  `search_parameters.sources`).  The new test class in
  `test_websearch.py` provides stricter coverage of the
  modern surface.  Module docstring updated to point readers
  to the new location.

- **End-to-end Claude API support across the pipeline (Stream B:
  pipeline strict-output).**  Stream A of this PR brings
  `AnthropicWebSearchBackend` to web-search-backend parity with
  OpenAI; this stream extends Claude support up the pipeline so
  that `AnthropicAdapter` can replace `OpenAIAdapter` for Stage-1
  web extraction without losing the strict-structured-output
  rigor that OpenAI gets via `response_format=json_schema`.

  Three coordinated changes in `src/metacouplingllm/llm/client.py`:

  1. **New optional field `LLMResponse.tool_uses`** (`list[dict]
     | None = None`).  Backward compatible -- consumers that
     only read `.content` and `.usage` continue to work.  When a
     Claude response contains `tool_use` blocks, the adapter
     populates this field so call sites can read structured
     output without re-parsing the raw provider response.

  2. **`AnthropicAdapter.chat()` opened for kwargs forwarding**
     via `**kwargs: Any` with a whitelist
     (`_ALLOWED_FORWARDED_KWARGS = {"tools", "tool_choice"}`).
     Unknown kwargs raise `TypeError` at the boundary so typos
     surface immediately rather than being silently swallowed.

  3. **Anthropic response extraction collects `tool_use` blocks**
     in addition to text blocks, populating
     `LLMResponse.tool_uses` when present.

  4. **Defensive belt against extended-thinking default drift**:
     new `AnthropicAdapter(extended_thinking=...)` constructor
     arg.  Defaults to `None` -> we do NOT send the `thinking`
     parameter -> Anthropic's documented default (extended
     thinking disabled) applies.  Callers who want extended
     thinking opt in explicitly with
     `extended_thinking={"type": "enabled", "budget_tokens": N}`.
     This locks in the current OFF behaviour against any future
     Anthropic API default change that could silently turn
     extended thinking on, which would balloon wall-clock for
     long-context calls (Stage-2's 63k-char system prompt would
     be especially sensitive).  Two new tests in
     `TestAnthropicAdapter` regression-guard both paths.

     Note: the 62-minute avocado-25 trace at
     `runs/avocado_2026-05-21_pr28_claude_25results_v4_retries/`
     was NOT caused by extended thinking (it was already off);
     it's just Sonnet 4.6's base latency on a 63k-char system
     prompt.  This belt is preventative, not remediation.

  Stage-1 extraction (`extract_web_map_signals` in
  `websearch.py`) gets a new Anthropic dispatch branch parallel
  to the existing OpenAI one.  When the LLM client is an
  `AnthropicAdapter`, the chat call now passes a new
  `_ANTHROPIC_WEB_MAP_SIGNALS_SUBMIT_TOOL` (wrapping the
  existing `_WEB_MAP_SIGNALS_SCHEMA`) via `tools=[...]` plus
  `tool_choice={"type":"tool","name":"submit_web_map_signals"}`
  to force Claude to call the submit tool.  The response parser
  now checks `response.tool_uses` first; on miss it falls back
  to `_extract_json_object(response.content)` for graceful
  degradation when Claude ignores the tool_choice.

  `scripts/trace_pipeline.py` gains a `LoggingAnthropicAdapter`
  class parallel to the existing `LoggingOpenAIAdapter`, so
  users who want to run end-to-end traces through Claude can
  swap adapters in `main()`.  Captures all the same artifact
  fields as the OpenAI logger, plus `response_tool_uses` for
  inspecting Claude's structured outputs.

  **Stage-2 (main framework analysis) and Stage-3
  (`_extract_map_data_from_analysis`) are unchanged.**  They
  already work today with `AnthropicAdapter` because neither has
  any backend-specific strict-mode dispatch -- both use plain
  chat with prompt-based JSON instructions.  Promoting Stage-3
  to strict mode for both backends would be a separable PR.

- **Bring `AnthropicWebSearchBackend` to parity with
  `OpenAIWebSearchBackend` after PRs #17 / #18 / #21 / #24.**
  Before this PR the Anthropic backend was significantly behind:
  a 3-line minimal prompt vs OpenAI's 45-line structured
  template, no default blocklist, no `tool_choice` forcing, no
  output-token scaling, no structured-JSON enforcement, no
  silent-fallback diagnostic, and `claude-opus-4-7` as the
  default model (expensive).  Eight changes brought it level:

  1. **Default model** bumped from `claude-opus-4-7` to
     `claude-sonnet-4-6` (~1.7-5× cheaper depending on
     input/output mix; Sonnet 4.6 still gets dynamic-filtering
     `web_search_20260209` via the existing
     `_WEB_SEARCH_MODEL_VERSIONS` table).
  2. **Rich prompt template** copied from OpenAI PR #18:
     "web research collector" role, DO-NOT clauses for
     prose/off-topic answering, 6 source-selection rules
     (peer-reviewed / government / international organizations
     preferred, avoid SEO/forums/duplicates, no padding), 5
     grounding rules (no inventing URLs / titles / dates /
     findings), and a 200-400 word `model_summary`
     requirement.
  3. **`submit_results` user-defined tool with `strict: True`**
     so Claude returns structured JSON via `tool_use` rather
     than free-form text.  Chosen over `output_config.format`
     json_schema directly because Anthropic's docs don't show
     an end-to-end example of strict-output mode combined with
     a server tool like `web_search`.  The tool schema mirrors
     `_OPENAI_WEB_SEARCH_RESULTS_SCHEMA` so both backends
     produce identical downstream shape.
  4. **`tool_choice = {"type": "tool", "name": "web_search"}`**
     forces the first turn to actually call `web_search`
     rather than answering from training data.  Anthropic
     analogue of OpenAI's `tool_choice="required"` (PR #18).
  5. **`max_tokens` scaling**: dataclass default bumped
     8192 → 12000 (matches OpenAI PR #24); per-call computes
     `effective_max_tokens = max(self.max_tokens,
     max_results * 1000)` so the model has room for 25+ rich
     summaries without truncation.
  6. **Default `blocked_domains`** = `["reddit.com",
     "quora.com", "pinterest.com"]` (mirrors OpenAI PR #18).
     Users who want everything can pass `blocked_domains=[]`.
  7. **Auto-include `code_execution` tool** when
     `web_search_20260209` is selected -- Anthropic
     requires the code execution tool to be enabled for
     dynamic filtering (per
     https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool).
     Conditional on the resolved tool version; older
     `web_search_20250305` does not need it.
  8. **Silent-fallback diagnostic warning** when Claude
     responds without calling `submit_results`.  Falls
     through to the existing citation-based parser
     (`_extract_anthropic_web_results`) so the call still
     returns something useful, but prints a warning so the
     "Claude obeyed search but ignored structured-output
     instruction" failure mode never goes silent.  Mirror of
     OpenAI PR #24's silent-fallback warnings.
  9. **Default to BASIC `web_search_20250305` instead of auto-
     inferring from the model.**  The live avocado-25 trace at
     `runs/avocado_2026-05-21_pr28_claude_25results_v4_retries/`
     showed Claude bypassing `submit_results` when the dynamic-
     filtering tool (`web_search_20260209` + `code_execution`)
     was in use, causing the structured-output path to fall
     through to bare title+url+page_age strings (each
     `model_summary` was just `(page age: <date>)`).  The
     dynamic-filtering combination forces `tool_choice` to
     `code_execution`, and Claude's turn effectively ends after
     code_execution returns -- so submit_results never gets
     called and citations never get written either.

     Basic `web_search_20250305` lets Claude call submit_results
     naturally OR write text with citations (~150 chars each),
     both significantly richer than the dynamic-filtering
     fallback.  Auto-inference (`_infer_web_search_tool_version`)
     is retained for callers who explicitly opt in via
     `tool_version="web_search_20260209"`.

     Also strengthened the prompt's submit_results instruction:
     "**REQUIRED FINAL ACTION**: After completing your web_search
     invocations, you MUST call the `submit_results` tool ... Do
     NOT end your turn with just text or tool_results."  Recency-
     bias plus imperative language reduces the bypass rate even
     in edge cases.
  10. **Always stream `messages.stream()` for web search**, not
      `messages.create()`.  Anthropic's SDK refuses non-streaming
     requests whose estimated generation time would exceed 10
     minutes ("Streaming is required for operations that may
     take longer than 10 minutes"), but the upfront refusal is
     calibrated only to `max_tokens` -- it can't see the
     wall-clock cost of server-side `web_search` +
     `code_execution` sub-calls.  Even small `max_tokens` calls
     can exceed 10 minutes when Claude dispatches multiple
     sub-searches with dynamic filtering, in which case the
     non-streaming connection would hang / error mid-call.
     Surfaced in the live avocado-25 trace at
     `runs/avocado_2026-05-21_pr28_claude_25results/` where
     `AnthropicWebSearchBackend.search()` was rejected upfront
     by the SDK.  `messages.stream(...).get_final_message()`
     returns the same `Message` shape so the downstream parsing
     path is unchanged regardless of request size.  The
     threshold pattern from `AnthropicAdapter` (text-only chat)
     doesn't transfer here because plain chat has predictable
     `max_tokens`-bound wall-clock while server tools don't.

  Two live-trace-surfaced bugs also fixed alongside (8) and (9):

  - **Wrong `code_execution` tool version**: `code_execution_20250522`
    was incorrect; the version Anthropic actually pairs with
    `web_search_20260209` is `code_execution_20260120`.  The
    API rejected the call with a 400 listing the correct version.
  - **Wrong `tool_choice` routing for dynamic filtering**: when
    `web_search_20260209` is in the tools list,
    `web_search` is NOT directly callable by the model -- it
    can only be invoked from inside `code_execution`.
    `tool_choice` now routes to `code_execution` when dynamic
    filtering is on (`web_search_20260209`) and stays on
    `web_search` for the basic `web_search_20250305`.

  New module-level constant
  `_ANTHROPIC_WEB_SEARCH_SUBMIT_RESULTS_TOOL` holds the tool
  definition; new helper
  `_extract_anthropic_submit_results_tool_use` parses
  Claude's `tool_use` block with `name == "submit_results"`
  and hands the results off to the existing
  `_normalise_backend_results` normaliser.

  **Breaking change for direct consumers**: `model` default
  changed from `claude-opus-4-7` to `claude-sonnet-4-6`.  Pass
  `model="claude-opus-4-7"` explicitly if you need Opus for
  quality reasons.  Also: `blocked_domains` default changed
  from `None` to `["reddit.com", "quora.com", "pinterest.com"]`.
  Pass `blocked_domains=[]` to restore the prior unfiltered
  behavior.

  11 new tests in `TestAnthropicWebSearchBackend` covering
  each axis above.  Pre-existing tests updated to handle the
  new 2-3-tool structure (web_search + submit_results +
  optional code_execution) in the captured tools list.
- **Raise the per-summary truncation cap that Stage-3 sees from
  200 to 2500 chars (new module-level constant
  `_MAX_WEB_SUMMARY_CHARS_IN_MAP_PROMPT`).**  Stage-3
  (`_extract_map_data_from_analysis`) reads parsed analysis text
  plus a per-result web-summary excerpt to extract structured
  map data (`receiving_countries`, flows, etc.).  The per-result
  excerpt was hardcoded to `summary[:200]` chars — sufficient
  for short hand-written summaries but too short for the new
  PR #18 / PR #24 era of 200-400 word `model_summary` blocks,
  especially destination-list sources like UN Comtrade tables
  where country names typically appear several hundred chars
  into the summary after dataset / methodology boilerplate.

  Concrete example from the avocado-25-results trace's W3
  (Mexico avocado exports by partner country in 2024): the full
  W3 summary lists 19+ destinations (USA, Canada, Japan, El
  Salvador, Honduras, Costa Rica, Spain, UAE, Netherlands,
  Kuwait, Guatemala, Bahrain, Hong Kong, China, Saudi Arabia,
  France, Belize, UK, Singapore, Malaysia).  The first 200
  chars of that summary contain only dataset-description
  boilerplate — Stage-3 saw none of those countries via the
  web-summary path and could only pick up destinations from the
  parsed analysis text (which itself emphasised a subset).
  Result: Stage-3's `receiving_countries` was `['USA', 'SLV',
  'HND']`, dropping Canada and Japan even though Stage-1 had
  emitted both at 0.9 confidence.

  At 2500 chars the substantive content of typical
  `model_summary` blocks survives intact, including the
  destination-list sentences.  The cap remains as a defensive
  ceiling against pathologically long future summaries.
  Stage-3 still has no count cap of its own — it just gets
  better grounding data.

  Note: Stage-3's destination count is governed by LLM judgment
  (no explicit cap in the prompt, schema, or post-extraction
  validator).  Stage-1 retains its `max_targets=6` and
  `min_confidence=0.7` defaults.  Relaxing Stage-1's caps was
  considered for the same PR but the Stage-3 truncation was
  identified as the higher-leverage bottleneck on map coverage,
  so PR #26 ships that alone.  Stage-1 cap tuning is a separate
  follow-up if traces still show sparse coverage.
- **Run BOTH ADM1 (subnational) and country-level pericoupling
  validations when an analysis spans both scales.**  Previously
  `_validate_pericoupling()` returned early once
  `_validate_adm1_pericoupling()` succeeded, so the country-level
  pair classification (e.g., MEX↔USA pericoupled, MEX↔CAN
  telecoupled) was never computed when a focal subnational
  region was also identified.  The formatted output for the
  Mexico-avocado trace (focal Jalisco/MEX014 + destinations
  USA/CAN/JPN/SLV/HND) showed only the subnational neighbor
  list — the user-visible country-level pair classifications
  silently disappeared.

  Both validators now run independently:
  - `parsed.pericoupling_info` holds the ADM1 result (as
    before); stays None when no subnational focal region is
    resolvable.
  - `parsed.country_pericoupling_info` is a new
    `ParsedAnalysis` field that holds the country-level pair
    classification result; stays None when only one country
    is detected.

  The formatter (`output/formatter.py`) renders both blocks
  when both are populated:
  ```
  PERICOUPLING DATABASE VALIDATION (SUBNATIONAL)
  ----------------------------------------
    Focal Region: Jalisco (MEX014)
    Domestic Neighbors: Aguascalientes (MEX001), ...
    Note: LLM classification is consistent with the ADM1 pericoupling database.

  PERICOUPLING DATABASE VALIDATION
  ----------------------------------------
    Focal Country: Mexico (MEX)
    Pair Results:
      Mexico (MEX) ↔ United States (USA): PERICOUPLED
      Mexico (MEX) ↔ Canada (CAN): TELECOUPLED
      Mexico (MEX) ↔ Japan (JPN): TELECOUPLED
    Note: LLM classification is consistent with the pericoupling database.
  ```

  **Breaking change for direct consumers of
  `parsed.pericoupling_info`**: for country-only analyses (no
  ADM1 focal region resolvable), the country-level result now
  lives in `country_pericoupling_info`, not `pericoupling_info`.
  Code that read `pericoupling_info` for country results in
  that case needs to also check `country_pericoupling_info`.
  Internal callers and the formatter are updated; external
  consumers of the public `AnalysisResult.pericoupling_info`
  attribute should migrate.
- **Wire Stage-1 supranational flows through to the map
  renderer (deferred piece from PR #24).**  PR #24 fixed the
  Stage-1 validator so LLM-emitted supranational receivers and
  flows (European Union / ASEAN / USMCA / NAFTA) survive
  normalization with their `target_supranational_members` and
  `source_supranational_members` fields populated.  But
  `_structured_web_flow_dicts()` — the function that repackages
  Stage-1's flows into the renderer's input shape — was still
  stripping the supranational marker fields, so a Stage-1
  Brazil → European Union flow arrived at the renderer with
  `target: "European Union"` and no member list.  The renderer
  would then try to look up "European Union" in the world
  shapefile, fail, and silently draw no arrow.

  This change makes `_structured_web_flow_dicts()` preserve
  `target_supranational`, `target_supranational_members`,
  `source_supranational`, and `source_supranational_members`
  when present, matching the shape produced by Stage-3's
  `_extract_map_data_from_analysis`.  Also updated the type
  hints on `_merge_map_flows` from `dict[str, str]` to
  `dict[str, object]` (the member-list values are not strings)
  and audited the merge logic to confirm flow dicts are
  appended verbatim without field-stripping — so supranational
  fields survive the merge.

  **User-visible effect today**: none, because Stage-3 reliably
  emits supranational flows itself and wins the merge dedupe on
  `(category, direction)`.  The value is defense-in-depth: if
  Stage-3 ever fails to emit an EU flow (timeout, JSON parse
  error, prompt regression), Stage-1's repackaged flow now
  carries enough data for the renderer to draw the EU bloc on
  its own.

  Source-side supranational rendering (e.g., a EU → Brazil
  capital flow) is still gated on the renderer's
  `_resolve_flow_endpoints` only consulting
  `target_supranational_members`.  The data plumbing is correct
  now so a future worldmap.py change can extend source-side
  bloc rendering without re-touching the Stage-1 path.
- **Fix two distinct silent failures in Stage-1 web extraction
  that both surfaced as `Structured web extraction accepted 0
  receiving systems`.**

  (a) `OpenAIWebSearchBackend.search()` previously capped output
  at `max_output_tokens=8000`, sufficient for 10 results × 300
  word summaries but too small for 25+ results.  Excess content
  was truncated, the JSON output broke, and the code silently
  fell back to URL-only source citations (titles==urls, no
  summaries).  Downstream Stage-1 then correctly emitted zero
  receivers because it had no grounded data — 21 of 25 evidence
  cards literally said *"No usable summary text was provided
  for map extraction"*.  Fix: bump the dataclass default to
  `max_output_tokens=12000` and scale
  `effective_max_tokens = max(self.max_output_tokens,
  max_results * 1000)` per call (1000 tokens/result is a
  generous margin: ~500 for a 400-word summary plus ~500 for
  title/URL/JSON overhead).  Also added two diagnostic warnings
  so the silent fallback never goes unnoticed again: a partial
  warning when `parsed_results < 0.5 * max_results` and a total
  warning when JSON parsing failed entirely but URL-only source
  citations exist.

  (b) `_normalise_country_entry` and `_normalise_flow_entry` in
  `extract_web_map_signals` silently dropped any LLM-emitted
  receiver/flow whose country was a supranational name
  (European Union / ASEAN / USMCA / NAFTA), because
  `resolve_country_code()` only checks ISO codes and
  `_ALIASES`, not `_SUPRANATIONAL_ALIASES`.  PR #22 taught the
  Stage-1 LLM to emit such names; the validator was never
  updated to accept them, making PR #22 effectively a no-op for
  Stage-1.  Observed in the Brazil-soy → EU trace where the
  raw LLM response correctly emitted
  `{"country":"European Union","confidence":0.98,...}` and
  three flows targeting/sourcing the EU, but the final
  pipeline output had `receiving_systems: []` and `flows: []`.

  Fix: extracted a `_resolve_country_or_supranational()` helper
  that tries `resolve_country_code()` first; on None, falls
  back to `expand_supranational()`.  If supranational lookup
  succeeds, the entry's `country` is set to the canonical
  display name (e.g., `"European Union"` regardless of whether
  the LLM said `"EU"`, `"e.u."`, or `"european union"`), and a
  `supranational_members` field is added carrying the member
  ISO codes.  Flow entries get parallel
  `source_supranational_members` / `target_supranational_members`
  fields.

  Downstream `_structured_web_receiving_codes()` and
  `_structured_web_spillover_codes()` (`core.py:~4180`) detect
  the `supranational_members` field and expand to the member
  ISO codes when building their "map-ready code set" return
  values — keeping the set semantically pure (ISO codes only)
  so existing callers that pass codes through
  `get_country_name()` or `ISO_ALPHA3_NAMES` continue to work.
  The display name "European Union" stays in the source
  signals dict so `format_web_map_signals_context()` (no code
  change needed there) renders it verbatim into the Stage-2
  analysis prompt.

  **Conservative scope:** `_structured_web_flow_dicts` and the
  Stage-1 → map renderer integration for supranational flow
  endpoints are deferred to a future PR — Stage-3's existing
  supranational path (`core.py:2987-3022` + PR #23's dissolved
  bloc renderer) already handles the rendering correctly, so
  the conservative scope leaves nothing visibly broken and
  avoids a risky `_merge_map_flows` audit.
- **Teach both extraction prompts that supranational unions are
  valid map targets.**  The supranational-rendering infrastructure
  has been in place since PR #5/#6 — `countries.py` knows
  `"european union"` → 27 ISO codes, `expand_supranational()`
  resolves it, `target_supranational` fields drive single-region
  rendering at the union centroid with all members highlighted —
  but neither extraction LLM was ever told it could *emit* a union
  name.  The Stage-1 web-extraction prompt
  (`extract_web_map_signals` in `websearch.py:~1817`) said *"Only
  include countries"* and used a schema field literally named
  `country`.  The Stage-3 map-extraction prompt
  (`_extract_map_data_from_analysis` in `core.py:~2790`) opened
  with rule #1 *"Use ISO alpha-3 codes (USA, BRA, CHN, MEX, JPN,
  etc)"* and defined `target` as *"ISO alpha-3 code of the
  importer/receiver"*.  Result: when the May-2026 avocado trace's
  W8 source named *"United States, Japan, Canada, and the
  European Union"* as virtual-water destinations, the Stage-1 LLM
  obediently dropped EU and emitted only USA/CAN/JPN; the Stage-3
  LLM never had a chance to surface it either.  The existing
  fallback at `core.py:2987-3022` ("the LLM may slip past rule
  #1") rarely fired because nothing was inviting the LLM to slip.

  Both prompts now ship a paragraph naming the four accepted
  unions (European Union, ASEAN, USMCA, NAFTA) and the
  prefer-specific-members rule that avoids double-counting when
  a source names both the umbrella and its constituent states.
  No schema, parser, or renderer changes — the field types were
  already `string` and the downstream code was ready and waiting.
- **Render supranational map targets as a dissolved bloc colored by
  focal adjacency, not as 27 individually-outlined members.**  Before
  this change, `_draw_supranational_highlight` in `worldmap.py`
  plotted each EU member country separately with a translucent
  `#1f77b4` blue overlay and `#0d3a66` outlines — so the internal
  France/Germany/etc. borders inside the bloc remained visible and
  every member appeared with its own coupling-category color
  underneath (a mix of pericoupling / telecoupling / na depending on
  the focal country).

  The function now:

  1. Dissolves all member geometries into a single (multi)polygon via
     `GeoSeries.union_all()` (replacing the now-deprecated
     `unary_union` attribute), so the bloc reads as one logical
     region with a single outline and no internal member borders.
  2. Picks the bloc's fill color by intersecting member ISOs with the
     focal country's pericoupled neighbors (already encoded in the
     `classification` dict):
     - **Pericoupling (bright green)** when at least one member
       shares a border with the focal country.  Russia → EU
       (Finland, Estonia, Latvia, Lithuania, Poland all border RUS),
       Norway → EU, Switzerland → EU all paint the EU as
       pericoupling.
     - **Telecoupling (light blue)** otherwise.  Brazil → EU,
       China → EU, Mexico → EU all paint the EU as telecoupling.
  3. Uses full alpha (1.0 instead of 0.30) so the bloc fill covers
     whatever per-country color the base classification layer
     assigned to individual members — completing the single-region
     illusion.

  Applies uniformly to all four supported unions (European Union,
  ASEAN, USMCA, NAFTA).  Signature of
  `_draw_supranational_highlight` now takes the additional
  `classification: dict[str, str]` and `colors: CouplingColors`
  positional args; the single call site in `_render_map` already had
  both in scope and was updated to pass them through.
- **Richer prompt + `tool_choice="required"` +
  `max_output_tokens` + default `blocked_domains` on
  `OpenAIWebSearchBackend`.**  The web-search call's prompt was
  previously a terse 8-line instruction ("Search the web for: X.
  Return JSON.  Keep summaries concise.").  Replaced with a
  structured ~40-line template covering: explicit role ("web
  research collector"), DO-NOTs (don't answer the user's
  question, don't write a prose report), 6 source-selection
  rules (prefer peer-reviewed / government / international
  organizations, avoid SEO/forums/duplicates, no padding), 5
  grounding rules (no inventing URLs/titles/dates/findings, no
  false attribution).  Each `model_summary` now asked for
  200–400 words instead of "concise and factual".  Adapted from
  a ChatGPT recommendation; the "evidence card rules" pieces
  stay in `extract_web_map_signals` (call #2) since our
  architecture keeps search and extraction separate.

  Parameters added to the OpenAI Responses-API call:
  - `tool_choice="required"` (was `"auto"`) — forces the model
    to invoke `web_search` rather than answering from training
    data.  Verified against OpenAI docs.
  - `max_output_tokens=8000` — defensive ceiling on response
    size; configurable via `OpenAIWebSearchBackend(client=...,
    max_output_tokens=N)`.

  Default `blocked_domains` on `OpenAIWebSearchBackend` now
  `["reddit.com", "quora.com", "pinterest.com"]` instead of
  `None`.  Users who want everything can pass
  `blocked_domains=[]` or supply their own list.

  Also added grounding rules to `extract_web_map_signals`'s
  user prompt (no inventing flows, no extrapolation across
  sources).  Same content discipline as the search call.

  ChatGPT also suggested `web_search_call.results` in
  `include` and `text.verbosity="high"` — I verified neither
  against current OpenAI docs and SKIPPED both.

  Note: this bullet was originally part of PR #18 but failed to
  reach `main` because PR #18 was merged after PR #17 had already
  squash-merged, leaving its commits stranded on the deleted
  PR #17 branch.  Re-landed via PR #21 as a cherry-pick.
- **Constrained vocabulary + anti-coining rules for §5 Cross-coupling
  Interactions, plus a prose-paragraph instruction for the Coupling
  transformations bullet.**  Two related issues observed in the
  May-18 avocado trace's §5 output:

  1. The LLM emitted **"Pericoupling leakage"** as a coined compound
     term that does not appear in the bundled corpus, the framework
     knowledge layer, or any prompt.  The model combined "pericoupling"
     + "leakage" by analogy because the concept (displacement to
     adjacent regions) needed a label and the framework didn't
     provide one.  §7 EVIDENCE COVERAGE (shipped in PR #17) detects
     such extrapolation post-hoc but doesn't prevent it.

  2. The **"Coupling transformations"** bullet rendered as visually
     empty because the LLM wrote its content as nested sub-bullets
     (Coupling / Potential decoupling / Recoupling), and
     `_extract_bullets` (`parser.py:405-414`) `.strip()`s leading
     whitespace, promoting nested children to siblings of the
     empty parent.

  Both fixes are scoped to §5 only (sending/receiving/spillover
  terminology in §2-§4 is legitimately framework-defined and not
  affected).

  §5 now ships with an **approved vocabulary** drawn from the
  metacoupling framework (Liu 2017 / Liu 2023) and corpus papers
  (Yang et al. 2018 on feedback; Zhao et al. 2021 on synergies and
  tradeoffs across SDGs in a metacoupled world; broader telecoupling
  literature on displacement and cascading effects).  Accepted
  terms include: Amplification, Offset, Spatial tradeoffs, Temporal
  tradeoffs, Synergies, Cascading effects, Feedback loops,
  Displacement, Coupling transformations (with the four phases
  noncoupling/coupling/decoupling/recoupling), and Spillover
  effects.  An explicit rule forbids coining compound terms by
  combining framework concepts with environmental-economics jargon
  (the "pericoupling leakage" / "telecoupling resilience" /
  "metacoupling efficiency" failure mode), with the "pericoupling
  leakage" case listed verbatim as a counter-example so the LLM
  sees the specific compound it is being told to avoid.

  The §5 Coupling transformations bullet now explicitly instructs
  the LLM to weave the four phases into a single prose paragraph
  rather than splitting into nested sub-bullets.  The instruction
  explains the reason ("the downstream parser flattens nested
  bullets, which causes the parent bullet to render as visually
  empty while its children appear as orphan siblings") so the LLM
  understands the constraint rather than just being told to obey
  it.

  A **Coverage rule** added below the vocabulary list explicitly
  marks it as a permissive menu (allowed terms) rather than a
  prescriptive checklist (required terms), heading off the
  LLM-as-checklist failure mode where the model would force weak
  claims about every listed term to feel "complete".  Typical §5
  output is 2-4 of the 9 approved interactions, not all 9.

  Deeper parser-level fix — making `_extract_bullets` preserve
  nesting and the formatter render parent → child trees — is
  deferred to a separate PR.
- **Clarify in the framework prompts that pericoupling adjacency
  works at any spatial scale, not just ADM1 / national.**  The
  prior wording in `METHODOLOGY_LAYER` and the §3 pericoupling-
  section gate (`OUTPUT_FORMAT_LAYER`) listed examples as
  "neighboring states/provinces, shared watersheds, cross-border
  ADM1 regions" — reading as if pericoupling were capped at those
  scales.  In principle pericoupling applies to any pair of
  geographically adjacent units (villages, municipalities,
  ecosystems, nature reserves, etc.).  The package's bundled
  pericoupling databases and map renderers still focus on country
  and ADM1 — the examples in the prompts have not been expanded,
  only the qualifier "at any spatial scale" was added so the LLM
  doesn't reject a legitimately sub-ADM1 pericoupling claim on the
  grounds of scale.

  Out of scope for this PR: tightening the "shared watersheds"
  example to make clear that watershed-sharing only qualifies as
  pericoupling when the systems are ALSO geographically adjacent —
  Nile basin Rwanda↔Egypt is co-basin but not adjacent, so
  telecoupling.  Deferred per user request; addressable in a
  follow-up PR.
- **Strict `json_schema` mode for OpenAI web-search +
  `extract_web_map_signals`.**  Both calls previously asked the
  model to emit JSON via prompt instructions and relied on
  `_extract_json_object` to recover from malformed output.  They
  now declare an explicit schema and OpenAI guarantees the
  response conforms.
  - `OpenAIWebSearchBackend.search()` adds a
    `text={"format": {"type": "json_schema", "name":
    "web_search_results", "strict": True, "schema": ...}}` payload
    to the Responses-API call (schema defined as the
    module-level `_OPENAI_WEB_SEARCH_RESULTS_SCHEMA`).
  - `extract_web_map_signals` detects when the client is an
    `OpenAIAdapter` (or subclass) and passes
    `response_format={"type": "json_schema", "json_schema": {
    "name": "web_map_signals", "strict": True, "schema": ...}}`
    via the adapter's new keyword-only `response_format`
    parameter (schema is the module-level
    `_WEB_MAP_SIGNALS_SCHEMA`).
  Non-OpenAI clients keep the prompt-based JSON path unchanged.
  The `_extract_json_object` fallback parser stays as a
  defensive measure for both paths.
- **`OpenAIAdapter.chat()` gains a keyword-only `response_format`
  parameter.**  Optional; when omitted the kwarg is not sent to
  the OpenAI SDK so existing callers don't break.  The retry
  paths (temperature, max_completion_tokens, capped max_tokens,
  rate-limit backoff) carry `response_format` through unchanged.

### Changed (breaking — web-search return shape)

- **Web-search backend dict key renamed: `snippet` → `model_summary`.**
  All four web-search backends (OpenAI, Anthropic, Gemini, Grok)
  and the DuckDuckGo fallback now return result dicts shaped
  `{title, url, model_summary}` instead of `{title, url, snippet}`.
  The rename makes the field name match its actual contents: for
  OpenAI / Gemini / Grok the model writes a summary in response
  to a prompt instruction, and for the DDG fallback the field
  carries the page-metadata body — none of these are verbatim
  page text in the way "snippet" implied.  Only the Anthropic
  backend's `model_summary` is actually a verbatim excerpt
  (Claude's `cited_text` field), and the rename leaves a
  docstring note on
  `_extract_anthropic_web_results` calling that out so callers
  aren't misled.

  Migration: callers reading `result.web_results[0]["snippet"]`
  will get `KeyError`; switch to `["model_summary"]`.
  `_normalise_backend_results` silently maps a legacy `snippet`
  key from upstream provider responses to `model_summary` so
  half-migrated providers don't break during transition.  The
  three downstream consumers in `core.py`
  (`format_web_context`, `_format_web_sources`,
  `_extract_map_data_from_analysis`) accept either key for the
  same reason.

### Added

- **`OpenAIWebSearchBackend.blocked_domains`** parameter (mirrors
  the existing Anthropic backend's `blocked_domains` field).
  Passed to OpenAI's web_search tool as `filters.blocked_domains`.
  Useful for excluding low-quality sources (Reddit, Quora, content
  farms) from search results.  Coexists with `allowed_domains`
  when both are set.  Gemini and Grok backends do not yet support
  blocklists — deferred (their APIs would need post-filtering).
- **Evidence cards, combined coverage notes, and suggested
  follow-up queries** surface from the web-search + main-analysis
  pipeline:
  - **`evidence_cards`** on `web_map_signals`: a new top-level
    array emitted by the web-extraction LLM call
    (`extract_web_map_signals`).  One entry per web result, each
    with `source_id` (W1..Wn), `claims_supported` (1–4 specific
    factual phrases), `relevance_score` (0.0–1.0), and
    `source_type` (academic / government / news / industry /
    NGO / etc.).  Lets downstream consumers weight sources by
    type and reason about which source supports which claim.
  - **`AnalysisResult.evidence_coverage_note`** (`str`):
    self-assessment by the MAIN analysis LLM call (§7 in the
    output format) of where the analysis is well-grounded vs
    thin.  Considers BOTH RAG literature AND web evidence,
    since only the main call sees both streams — a web-only
    coverage note would be misleading because the RAG corpus
    may cover gaps the web search missed.  Mirrored from
    `parsed.evidence_coverage_note`; rendered into `formatted`
    as a "7. Evidence Coverage" block; empty string when the
    LLM omitted §7 (backward-compatible).
  - **`AnalysisResult.suggested_followup_queries`** (`list[str]`):
    3–5 short web-search query strings the web-extraction LLM
    proposes to fill gaps in the WEB evidence (RAG-side gaps are
    discussed in `evidence_coverage_note` instead).  Surfaces in
    `formatted` as a bullet footer beneath the EVIDENCE COVERAGE
    block.  Users can run them manually via
    `assistant.refine(query)` or programmatically for auto-
    deepening loops.
- **`web_search_max_results` default raised from 5 to 10** to
  give the new combined coverage assessment richer evidence by
  default.  Token cost on the search call rises ~30–50%; users
  who want the previous behaviour can pass `web_search_max_results=5`
  explicitly.

- **`AnalysisResult.flow_parse_warnings`** — list of flow-direction
  strings the legacy regex map path could not resolve into endpoints.
  Each entry carries `direction`, `category`, and `reason`. Empty when
  all flows parsed cleanly. Mirrored to `logger.warning(...)` at the
  moment of failure. Only populated by the legacy text-extraction map
  path; the structured (`parsed.map_data`) path keeps its existing
  `logger.debug` for dropped entries.
- **Supranational entity recognition** in the flow resolver: `EU`
  (27 members), `ASEAN` (10 members), and `NAFTA` / `USMCA`
  (3 members) are now recognised as flow endpoints.  The map
  renderer treats them as **single regions** — the union centroid
  is the arrow target, member countries are highlighted with a
  translucent overlay, and the arrow is labelled with the
  supranational name.  Expansion is **conditional**: if any member
  country is already mentioned in the same endpoint context, the
  supranational mention is treated as redundant and skipped to avoid
  visual double-counting.  New helpers `expand_supranational(name)`
  and `supranational_display_name(member_codes)` live in
  `metacouplingllm.knowledge.countries` (internal — not exported
  from the top-level package).
- **Supranational recognition on the primary map path**
  (`_extract_map_data_from_analysis`).  When the structured-extraction
  LLM call returns a flow whose `target` field is an umbrella name
  (`"European Union"`, `"EU"`, `"ASEAN"`, `"NAFTA"`, `"USMCA"`)
  rather than an ISO 3166-1 alpha-3 code, the post-processor stamps
  the same `target_supranational` / `target_supranational_members`
  fields the resolver path stamps.  Same conditional rule applies —
  the umbrella is dropped if any member ISO code is already in
  `receiving_countries` or `spillover_countries`.  Closes the gap
  where these flows were silently dropped on the primary path even
  after the resolver-path single-region rendering was added.
- **Flow-category alias table** (`_FLOW_CATEGORY_ALIASES`).  LLMs
  occasionally emit narrower or near-synonym category labels (e.g.
  `"goods"`, `"money"`, `"electricity"`, `"tourism"`, `"livestock"`,
  `"info"`) instead of the six canonical Liu 2017 categories.  The new
  module-level alias table maps 37 such labels onto the right canonical
  bucket (`matter` / `capital` / `information` / `energy` / `people` /
  `organisms`) before validation, so the flow survives instead of being
  silently dropped.  A new `_normalize_flow_category(raw)` helper does
  the lookup; both `_extract_map_data_from_analysis` and the structured-
  extraction supplement now use it (replacing two ad-hoc local rewrite
  dicts).  Genuinely ambiguous terms (`power`, `products`, `resources`,
  `services`, `economic`, `seeds`, `crops`) are still rejected on
  purpose, with rationale in code comments.

### Changed

- **`MetacouplingAssistant._resolve_flows_for_map`** now returns
  `tuple[list[dict], list[dict]]` — `(resolved_flows, parse_warnings)` —
  rather than a bare `list`.  Same for
  `_resolve_flows_for_adm1_map`.  Internal helpers; this is not part
  of the user-facing API, but downstream code that imports them must
  adopt the tuple unpack.
- Flow dicts emitted for supranational targets now carry two extra
  keys: `target_supranational` (the canonical display name) and
  `target_supranational_members` (the list of member ISO codes).
  Country-pair flows are unchanged.
- Loosened three prompt-budget caps in
  `_extract_map_data_from_analysis` so the second LLM call sees
  enough context to recover bilateral specifics:
  - Flow `description` cap raised from 100 → 500 chars.  Bilateral
    country lists ("Henan, Shanghai, Liaoning, …") frequently sit
    past char 100 and were being truncated mid-word.
  - System text cap raised from 400 → 800 chars **and** fields are
    now emitted in priority order — `name` and `geographic_scope`
    first, then `human_subsystem` / `natural_subsystem` /
    `description`, then any unexpected fields.  Guarantees the
    high-signal `geographic_scope` field reaches the LLM even when
    subsystems are verbose.
  - Hardcoded `[:10]` cap on web snippets replaced with a new
    module constant `_MAX_WEB_SNIPPETS_IN_MAP_PROMPT = 100`.  The
    user's `web_search_max_results` setting now flows through to the
    map-extraction LLM (previously, anything above 10 was silently
    dropped at the extraction step).  The constant acts purely as a
    defensive ceiling against pathological configs.
  No user-facing API changes; existing callers and tests unaffected.
- Loosened the draft-summary caps in
  `_structured_extract_supplement` to mirror the
  `_extract_map_data_from_analysis` changes above:
  per-flow `description` cap 100 → 500 chars, and the three
  per-system subfield caps (`human_subsystem`, `natural_subsystem`,
  `geographic_scope`) each raised 120 → 400 chars.  These caps
  govern the brief recap of the parsed analysis that the supplement
  LLM uses to identify what's already covered, so undersized caps
  were producing duplicate "additional mention" suggestions for
  content that the draft already had.  Per-call cost increase is
  ~+400 tokens; no user-facing API changes.
- Brought RAG-only LLM passage budget to parity with the framework
  path.  `_analyze_rag_only` previously sent only ~300-char excerpts
  of each retrieved chunk to the LLM (via the dual-purpose
  `format_evidence` helper), while the framework analysis path sent
  up to 5000 chars per passage via the prompt builder — a ~16×
  asymmetry that severely under-used retrieved evidence in RAG-only
  mode.  `format_evidence` gains a new keyword-only `max_chars`
  parameter; when provided, the function renders FULL chunk text
  capped at that value instead of a short excerpt.
  `_analyze_rag_only` now passes `max_chars=_LLM_PASSAGE_MAX_CHARS`
  (5000) so the LLM sees the same per-passage budget as the
  framework path.  Display-path callers (`_build_result`) keep the
  default `max_chars=None` and continue to render readable
  ~300-char excerpts for the user.  The new parameter is
  keyword-only with a backward-compatible default; existing public
  callers of `format_evidence` are unaffected.

### Fixed

- The user-facing map-type notice ("a country-level metacoupling
  map has been generated" vs the ADM1 variant) could disagree with
  the actual rendered figure when the renderer's ADM1 attempt fell
  through to a country-level map (e.g. `plot_focal_adm1_map`
  raised on a missing shapefile region).  Previously `_build_result`
  recomputed the type from `parsed.map_data["adm1_region"]` +
  `_resolve_adm1_from_analysis` — the same inputs the renderer
  used to *try* the ADM1 path — so a silent fall-through left the
  notice claiming "ADM1" while `result.map` was a country-level
  figure.  Fixed by recording the actually-rendered type in
  `self._last_map_type` from inside `_generate_map` (only after a
  successful render) and having `_build_result` read it instead of
  recomputing.  No public API change.
- `_validate_adm1_pericoupling` was unconditionally writing
  `"LLM classification is consistent with the ADM1 pericoupling
  database."` to `parsed.pericoupling_info["note"]` regardless of
  whether the LLM's classification actually agreed with the
  database — the country-level sibling `_validate_pericoupling`
  performed a real comparison, but the ADM1 path was just stamping
  the text.  Fixed by classifying each mentioned ADM1 region
  (via `_extract_mentioned_adm1_from_text`) against the focal's
  database neighbour set and emitting a "Consider revising."
  warning on mismatch (mirrors the country-level branching
  exactly: warn if DB shows adjacent partners but the LLM didn't
  classify as pericoupling, or if DB shows only non-adjacent
  partners but the LLM didn't classify as telecoupling).  When no
  `coupling_classification` text is present the note now reads
  neutrally instead of claiming consistency that wasn't checked.
  No public API change.
- `_chunk_markdown` (the corpus chunker) was capping chunks by
  **word count** (`max_chunk_words=250`) but had no char-based
  cap.  When a section's body was dense (long table cells,
  scientific identifiers, URLs), 250 "words" could exceed 5,000
  chars — and those chunks were then silently truncated by
  `format_evidence(..., max_chars=_LLM_PASSAGE_MAX_CHARS)` when
  the LLM received them.  Measured on the bundled corpus, 6 of
  10,032 chunks exceeded 5,000 chars; the worst was 13,488 chars
  (losing ~63% of its content on truncation).  Fixed by adding a
  new `_CHUNK_HARD_CHAR_CAP = 5000` constant plus a
  `_split_oversized` helper that splits oversized chunks on the
  best available boundary (paragraph → sentence → word → hard
  char position).  After this change every chunk fits within the
  LLM passage budget by construction.  Bundled
  `chunk_embeddings.npy` and `chunk_embeddings.manifest.json` are
  regenerated as part of this PR (chunk count rises from 10,032
  to 10,039; manifest fingerprint changes).
- `tests/test_rag.py::TestEmbeddingRetriever::test_query_returns_results_with_precomputed`
  fed the retriever a 384-dim precomputed embedding array but never
  overrode the embedder, so `EmbeddingRetriever.query()` lazily
  loaded the real `BAAI/bge-base-en-v1.5` model (768-dim) and the
  cosine-similarity matmul (`chunk_vecs @ query_vec`) failed with a
  `ValueError: ... size 768 is different from 384`.  Fixed by
  installing a small `_FakeEmbedder` that emits a 384-dim query
  vector — mirroring the pattern the sibling
  `test_deduplicates_by_paper_key` already uses.  No production-code
  change; pre-existing test bug (default embedding model has been
  768-dim since the initial commit) that was masked whenever
  `fastembed` was unavailable, since the whole class is skipped
  under `@pytest.mark.skipif(not HAS_FASTEMBED, ...)`.
- Auto-map dispatcher had two related bugs that combined to skip
  legitimately-renderable maps and over-zoom into ADM1 when the
  user asked at country scale.  Observed on a Mexican-avocado
  trace: the LLM's structured map extraction produced
  `focal_country="MEX", adm1_region="MEX016"` (Michoacán) cleanly,
  but the map was skipped entirely and the user-facing notice
  claimed the focal geography was "below country/ADM1 scale".
  Two fixes, both in `_generate_map` / `_has_unsupported_automap_scope`
  in `core.py`:
  - **Trust the LLM's structured extraction.**
    `_has_unsupported_automap_scope` previously ran a regex over
    the prose looking for keywords like `watershed`, `municipality`,
    `reserve`, etc. and short-circuited the map render whenever
    any matched — even when the LLM had already produced a
    validated `focal_country` / `adm1_region` ISO code.  Now the
    structured extraction is authoritative: if `parsed.map_data`
    has either field set, the regex never fires.  The prose-keyword
    fallback only runs when the LLM produced no structured focal at
    all (preserving the helpful "sub-ADM1 geography" notice for the
    genuine watershed-only case).
  - **Respect the user's framing for map scale.**  When the LLM
    stamps an `adm1_region` in the extraction but the user's
    original query named no ADM1 region (e.g. "avocado trade in
    Mexico" mentions no Mexican state), the dispatcher now drops
    the ADM1 and renders country-level.  Explicit subnational
    queries ("avocado production in Michoacán, Mexico") still
    render ADM1 as before — the override only fires when the user's
    framing is country-level.  Country names that double as state
    names ("Mexico" the country = Estado de México the state) are
    correctly treated as country mentions via a
    `resolve_country_code` precedence check in the new
    `_user_query_mentions_adm1` helper.  ISO-style codes ("MEX016")
    in the query are also recognised as ADM1 mentions.  No public
    API change.

## [0.1.3] — Turn-scoped citation markers `[Tk:N]`

Not tagged or published to PyPI; these changes ship in 0.2.0.

Multi-turn citation disambiguation. **Recommended upgrade for anyone
using `refine()` or follow-up `analyze()` calls in RAG-only mode.**

**Breaking change**: the pre-v0.1.3 public citation API is gone.
Callers that imported ``sanitize_citations``, ``extract_cited_ids``,
or ``CITATION_PATTERN`` from ``metacouplingllm`` /
``metacouplingllm.knowledge.citations`` must migrate to the new
turn-scoped equivalents:

| Removed (pre-v0.1.3)          | New (v0.1.3+)                   |
|-------------------------------|---------------------------------|
| ``sanitize_citations(text, n_valid)`` | ``sanitize_turn_citations(text, turn_passage_counts, turn_web_counts, current_turn)`` |
| ``extract_cited_ids(text)``   | ``extract_turn_cited_ids(text)`` (returns ``set[tuple[int, str, int]]``) |
| ``CITATION_PATTERN``          | ``TURN_CITATION_PATTERN``       |

End-user code that only uses ``MetacouplingAssistant.analyze()`` /
``refine()`` and consumes ``AnalysisResult`` / ``RAGResult`` is
unaffected — sanitization is internal.

- **Grammar change.** Literature citations are now emitted as
  ``[Tk:N]`` and web citations as ``[Tk:Wn]``, where `k` is the
  1-indexed turn number and `N`/`n` is the passage/web-source ID
  within that turn. Previously, each turn re-numbered passages from
  `[1]` — so turn 1's `[1]` and turn 2's `[1]` could refer to
  different papers, and conversation history preserved both messages
  verbatim. With the new grammar, once a citation is emitted it is
  unambiguous forever: turn 1's `[T1:3]` always means turn 1's 3rd
  passage, even when read inside a later turn.
- **Back-references allowed.** The LLM may now cite prior-turn
  evidence by copying the exact token verbatim — e.g., a turn-2
  answer can say *"extending [T1:3] with the new data shows..."* —
  because past-turn tokens stay valid.
- **New sanitizer.** ``metacouplingllm.knowledge.citations.sanitize_turn_citations(text, turn_passage_counts, turn_web_counts, current_turn)``
  validates each ``[Tk:N]`` and ``[Tk:Wn]`` against per-turn passage /
  web counts recorded on the assistant. Forward references
  (``[Tk:N]`` with `k > current_turn`), out-of-range IDs, and bare
  ``[N]`` / ``[W1]`` slips from the LLM are stripped — the latter
  silently as a defensive measure, with no public legacy API kept.
- **Prompt rewrite.** ``CITATION_RULES_LAYER`` and
  ``_RAG_ONLY_SYSTEM_PROMPT`` were rewritten to teach the new grammar
  explicitly. Each ``<retrieved_literature>`` / ``<web_search_results>``
  block now carries a ``turn="k"`` attribute, and each ``<passage>``
  inherits the same. The LLM uses these attributes to assemble the
  citation token.
- **Renderer change.** ``REFERENCES`` and ``WEB SOURCES`` blocks in
  ``AnalysisResult.formatted`` and ``RAGResult.formatted`` now show
  each entry with its turn-scoped label (``[T1:1] Title…``,
  ``[T2:W3] Title…``). The ``_renumber_citations_sequentially``
  helper that re-mapped sparse ``[N]`` markers in RAG-only mode is
  removed — the LLM emits stable tokens directly, so no remapping is
  needed. ``RAGResult.references`` lists only **current-turn**
  citations; prior-turn back-references are deliberately excluded
  (they belong to the prior turn's reference block).
- **Plumbed through.** ``PromptBuilder.build_initial_message`` and
  ``build_refinement_message`` gained a ``turn`` kwarg.
  ``format_web_context``, ``format_evidence``, ``annotate_citations``,
  and ``annotate_web_citations`` likewise. ``MetacouplingAssistant``
  records ``_turn_passage_counts``, ``_turn_web_counts`` (and the
  RAG-mode equivalents) on every retrieval so the sanitizer can
  validate any back-reference, no matter how old.
- **Migration note.** Older saved conversations contain bare ``[N]``
  / ``[W1]``; the new run will silently strip those on the next
  refine and emit ``[Tk:N]`` going forward. History is not
  retroactively rewritten — the fix is preventive (correct grammar
  from the start), not corrective.

## [0.1.2] — Bundled-data loader fix (Critical)

Bug fix release. **All v0.1.0 / v0.1.1 users should upgrade.**

- **Fixed**: `resources.files("metacoupling")` was hardcoded in three
  places (`knowledge/literature.py`, `knowledge/pericoupling.py`,
  `knowledge/adm1_pericoupling.py`) — leftover from the
  `metacoupling -> metacouplingllm` rename. The `try/except
  ModuleNotFoundError` wrapper made it fail silently, returning an
  empty database. Symptoms users saw:
  - `[RAG] WARNING: No literature database loaded.`
  - `[MetacouplingAssistant] WARNING: RAG engine loaded but has 0 chunks.`
  - `Pre-retrieval RAG: 0 passages.`
  - `total_papers: 0` from `get_database_info()`
  - All paper recommendations and country/ADM1 pericoupling lookups
    silently returning empty results.
- **Fix**: All three `resources.files(...)` calls now correctly
  reference `"metacouplingllm"`. After upgrading, the bundled
  literature database loads with **265 papers** (249 with
  keywords) and the RAG engine finds **10,032 chunks** as designed.
- **No API or behavior changes** beyond the loader fix — same module
  layout, same public interface.

## [0.1.1] — Author metadata fix

Metadata-only release. No code or behavior changes.

- **Fixed**: PyPI's project page now shows all six authors (Xiang Yu,
  Yingjie Li, Zihan Zheng, Nan Jia, Xin Lan, Jianguo Liu) on the
  `Author:` line. In `0.1.0`, Xiang Yu's name was being rendered only
  on the `Maintainer:` line because PEP 621 splits authors with emails
  into a separate `Author-email:` METADATA field, and PyPI's UI then
  showed only the email-less authors under "Author:". Removing the
  email from Xiang Yu's `authors` entry (it stays on the
  `maintainers` entry) consolidates all six names under a single
  `Author:` field. The maintainer email is unchanged.
- **No source-code changes** — this is purely a packaging metadata fix.

## [0.1.0] — Initial Release

The initial public release. This version packages a complete
metacoupling-framework research assistant built around:

- A multi-layer prompt builder that injects framework definitions,
  curated case examples, country/ADM1 pericoupling-database hints,
  and optional web-search context into the system prompt.
- A pre-retrieval RAG pipeline over a bundled corpus of 262 peer-
  reviewed telecoupling papers (~6,400 text chunks), using BGE-small
  semantic embeddings with a TF-IDF fallback.
- Structured-output parsing, pericoupling validation against a curated
  country-pair and ADM1-adjacency database, optional literature
  recommendation, and optional country-level / subnational map
  generation.

### RAG pipeline

- **Default `rag_mode="pre_retrieval"`.** Corpus passages are retrieved
  from the research description **before** the LLM call, embedded in
  the user message as a labeled `<retrieved_literature>` XML block,
  and the LLM cites them inline as `[1]..[N]`. A legacy
  `rag_mode="post_hoc"` path remains available for users who prefer
  keyword-overlap citation annotation after generation.
- **`CITATION_RULES_LAYER`** — a system-prompt layer that defines the
  `[1]..[N]` citation grammar, forbids inventing citations, requires
  passages to directly support the claim, and notes that citation
  numbering is **turn-local** (the same number may refer to different
  papers across turns).
- **`sanitize_citations(text, n_valid)`** in
  `metacoupling.knowledge.citations`: strips out-of-range bracket
  tokens from the LLM response, logs a `WARNING` naming the stripped
  IDs, and runs an idempotent whitespace/punctuation cleanup so the
  text reads naturally after stripping.
- **Labeled merged query on `refine()`.** Follow-up calls re-run
  retrieval using a structured query that combines the original
  research question and the refinement text, anchoring retrieval to
  the original topic while letting the refinement steer the new
  passage pool.
- **Default `rag_top_k=8`** (enough passages for literature-grounded
  generation without a cross-encoder reranker). Reranking is deferred
  to a future phase.
- **Multi-chunk retrieval per paper (`rag_max_chunks_per_paper`,
  default 3).** A single highly-relevant paper often has its key
  evidence scattered across several sections (Introduction / Methods
  / Results / Discussion), AND long sections are often split by the
  chunker into multiple distinct sub-topic chunks (e.g., § 4.1
  Inbound vs § 4.2 Outbound both tagged as "4. Results"). The legacy
  retriever enforced "one chunk per paper", collapsing all of that
  into a single chunk — typically a high-level Discussion summary
  for abstract queries. The new retriever uses a **two-pass**
  selection: pass 1 prefers chunks from distinct sections per paper
  (buys section diversity first); pass 2 fills any remaining
  per-paper budget from the deferred same-section chunks (so long
  sections split into several sub-topic chunks can still contribute
  multiple chunks when budget allows). The total is capped by
  ``rag_max_chunks_per_paper`` (default ``3``). Set to ``1`` to
  restore legacy behavior, or raise to ``5`` (or higher) for a
  systematic framework paper where bilateral / quantitative case-
  study data is spread across many sub-topics of one section. The
  cap applies to both the embeddings backend and the TF-IDF fallback
  and is plumbed through ``RAGEngine.retrieve()`` and
  ``retrieve_for_analysis()``.
- **Optional structured-extraction supplement
  (`rag_structured_extraction=True`).** In pre-retrieval mode, a
  second schema-validated LLM pass scans the already-retrieved
  passages for systems and flows the free-form draft may have
  under-specified — addressing the common failure mode where content
  about receiving systems or flows is scattered across multiple
  sections of the same paper. The supplement covers all three
  system roles (sending, receiving, spillover) plus a supplementary-
  flows list, each item carrying evidence-passage IDs. Results are
  rendered as a visibly labelled ``SUPPLEMENTARY STRUCTURED
  EXTRACTION`` block between the main analysis and the
  ``SUPPORTING EVIDENCE FROM LITERATURE`` section, and exposed
  programmatically as ``AnalysisResult.structured_supplement``. The
  main analysis body is never silently rewritten — the reader can
  always tell LLM-authored content from RAG-extracted content.
  Disabled by default because it adds one LLM call per turn.
  - **Supplement → map bridge.** When ``auto_map=True`` and the
    supplement surfaced specific countries, they are merged into
    ``parsed.map_data['receiving_countries']`` and
    ``['flows']`` via a new
    ``MetacouplingAssistant._merge_supplement_into_map_data()``
    helper. The merge is additive — it never removes or overwrites
    entries produced by the primary
    ``_extract_map_data_from_analysis`` pass; it only fills in
    bilateral partners the analysis text abstracted as "foreign
    countries". Country names are resolved to ISO alpha-3 via the
    existing ``resolve_country_code`` helper; unresolvable names are
    logged and skipped. Supplementary-flow ``direction`` strings are
    parsed into source/target ISO codes using the shared
    ``_FLOW_ARROW_RE`` regex.
  - **Full-length passages to both LLMs.** Removed the 600-char
    passage truncation in the structured-extraction helper and
    raised ``_PASSAGE_MAX_CHARS`` in the main prompt builder from
    800 → 5000. The prior caps were artifacts of early
    cost-sensitivity but were losing ~50–65% of every chunk's
    content — specifically the bilateral country data that lives
    past the section-opening summary in long Results sections (e.g.,
    "Korea (2.65 MtCO2), Japan (1.92 MtCO2)" at char 689 in Duan
    2022 § 4. Results). The chunker already caps chunk size
    naturally (p99 = 1927 chars, max observed = 4687), so 5000 is
    effectively a no-op cap for legitimate chunks while still
    bounding pathological outliers.
  - **Per-country extraction rule.** The structured-extraction
    prompt now explicitly instructs the LLM that when a passage
    names specific countries with numeric values (e.g., "Korea
    (2.65 MtCO2), Japan (1.92 MtCO2), Russian Federation (1.46
    MtCO2)"), each country must be emitted as its own entry in the
    appropriate ``additional_{sending,receiving,spillover}_mentions``
    list — not collapsed into a grouped abstraction like "Pacific
    Rim countries". Numeric values are retained parenthetically in
    the ``name`` field. Per-list caps raised from 6 → 12 so bilateral
    breakdowns have room.

### Corpus quality and chunk integrity

- **Cross-platform chunk ordering.** `RAGEngine.load()` sorts
  `glob("*.md")` by the pure-string filename (`key=lambda p: p.name`)
  so the chunk index is identical on Windows, Linux, and macOS.
  Without this, Python's case-insensitive `Path.__lt__` on Windows
  would place filenames beginning with lowercase letters (`da Silva`,
  `de Lucio`, ...) in different positions from Linux/macOS, silently
  corrupting the chunks-to-embeddings mapping.
- **Manifest integrity check.** `chunk_embeddings.manifest.json`
  ships alongside `chunk_embeddings.npy` with a SHA-256 fingerprint
  of the chunk order and build metadata. `EmbeddingRetriever.__init__`
  recomputes the fingerprint at load time and raises `RuntimeError`
  on mismatch, so chunk-vs-embedding drift can never silently corrupt
  retrieval.
- **Three-layer reference filter** in `_chunk_markdown()`:
  - `_truncate_at_references(text)` drops everything from the first
    "References"/"Bibliography"/"Literature Cited" heading onward
    before chunking starts.
  - `_is_reference_heading(heading)` rejects bibliography-style
    headings, including numeric-prefixed artifacts like `"2016. ..."`
    and `"708. ..."`.
  - `_looks_like_reference_chunk(text)` is a multi-signal heuristic
    that scores each chunk on year-count, author-pattern count,
    reference-term count (doi, proceedings, editors, pages, …), URL
    presence, and page-reference presence. Chunks that look like
    bibliography entries are dropped even when they survive the
    heading-level filters.
  - Net effect: ~33% of chunks that old versions of the chunker
    produced were bibliography junk. The current corpus indexes
    roughly 6,400 chunks instead of ~9,600, raising the precision of
    the `SUPPORTING EVIDENCE FROM LITERATURE` block.
- **Topic-relevance rule for web extraction.** The structured
  `extract_web_map_signals()` LLM call is explicitly told to ignore
  trade data about unrelated products, sectors, or commodities even
  when the focal country is mentioned — so a study about feed barley
  no longer pulls Hong Kong sheep-offal exports onto the map.
- **Correct country-arrow origins.** `_get_country_centroid()` merges
  all rows matching a given ISO code via `union_all()` and picks the
  representative point of the **largest polygon**, so the UK centroid
  lands on Great Britain rather than on the British Sovereign Base
  Areas in Cyprus, France's centroid on the European mainland rather
  than on an overseas territory, etc.

### Tests

- 629+ unit and integration tests spanning prompt assembly, RAG
  retrieval, citation sanitization, refine() behavior, manifest
  integrity, chunk-order determinism, reference-filter heuristics,
  pericoupling databases, map rendering, and LLM-client adapters.

### Known limitations

- **Stale citation tokens across turns.** *Resolved in v0.1.3* — see
  the [0.1.3] entry. Turn 1's `[1]` and turn 2's `[1]` no longer
  collide because the new grammar emits `[T1:N]` and `[T2:N]`
  respectively. Pre-v0.1.3 saved conversations still contain bare
  `[N]` tokens; running `refine()` under v0.1.3 will silently strip
  them and emit the new turn-scoped form going forward.
- **No second-stage reranking.** A cross-encoder reranker over the
  top-k retrieved passages is planned but not shipped; pre-retrieval
  currently uses the raw BGE-small ranking.
