# Run-to-run variability of the palm oil analysis

Written by stability_tables.py from the ten runs (run_01, run_03, run_05, run_07, run_08, run_10, run_11, run_12, run_13, run_14), re-parsed in reparsed/, and the Section 4.2 run (../indonesia_palm_oil_2026-11-16_gpt-6.1-sol_max_lenient_full-extraction). Among the repeats, means are over the 45 pairs of runs; against Section 4.2, over the 10 pairs that include it.

## Evidence retrieval (Table S3 Panel A; Fig. 3a)

| Evidence | Per run | Distinct across runs | Mean Jaccard similarity |
|---|---|---|---|
| Literature passages | 8 | 8 | 1.00 |
| Web pages | 25 | 94 | 0.25 |
| Web domains | 16–20 | 40 | 0.55 |

## Systems (Table S3 Panel A; Fig. 3a)

Focal system (country, mode): IDN, national (10)

| Partner | Label | Runs | In Section 4.2 |
|---|---|---|---|
| China | TELECOUPLED | 10 | yes |
| India | PERICOUPLED | 10 | yes |
| Pakistan | TELECOUPLED | 10 | yes |
| European Union | TELECOUPLED | 9 | yes |
| United States | TELECOUPLED | 8 | yes |
| Malaysia | PERICOUPLED | 5 |  |
| Bangladesh | TELECOUPLED | 4 |  |
| Switzerland | TELECOUPLED | 2 | yes |
| Australia | PERICOUPLED | 1 |  |
| Japan | TELECOUPLED | 1 |  |
| Singapore | PERICOUPLED | 1 |  |

Candidate spillover systems (runs naming one in each place): Malaysia (8); Kalimantan (1); Pakistan (1); Singapore (1)

Validation notes: 'LLM classification is consistent with the coupling database.' (10)

Receiving systems in the web evidence (each counted once per run): 54; named as partners in the same run: 52; not named: [('run_11', 'JPN'), ('run_11', 'USA')]

## Flow categories, agent categories and mapped flows (Table S3 Panels B and C)

| Coupling type | Flow categories (runs) | Agent categories (runs) |
|---|---|---|
| intracoupling | capital 10, energy 10, information 10, matter 10, people 2 | firms / traders / corporations 10, governments / policymakers 10, individuals / households 10, organizations / NGOs 10, non-human agents 6 |
| pericoupling | capital 10, matter 10 | firms / traders / corporations 10, governments / policymakers 10, individuals / households 10, organizations / NGOs 4 |
| telecoupling | capital 10, information 10, matter 10, energy 2 | firms / traders / corporations 10, governments / policymakers 10, individuals / households 10, organizations / NGOs 10, non-human agents 2 |

| Mapped flow (category, source, target, bidirectional) | Runs |
|---|---|
| capital, CHN → IDN | 10 |
| capital, European Union → IDN | 10 |
| capital, IND → IDN | 10 |
| capital, PAK → IDN | 10 |
| information, IDN → European Union, bidirectional | 10 |
| matter, IDN → CHN | 10 |
| matter, IDN → European Union | 10 |
| matter, IDN → IND | 10 |
| matter, IDN → PAK | 10 |
| capital, USA → IDN | 9 |
| matter, IDN → USA | 9 |
| capital, MYS → IDN | 5 |
| matter, IDN → MYS | 5 |
| capital, BGD → IDN | 4 |
| information, USA → IDN | 4 |
| matter, IDN → BGD | 4 |
| information, IDN → CHN, bidirectional | 3 |
| information, IDN → USA, bidirectional | 3 |
| capital, CHE → IDN | 2 |
| capital, JPN → IDN | 2 |
| energy, IDN → European Union | 2 |
| information, IDN → CHE, bidirectional | 2 |
| information, IDN → PAK, bidirectional | 2 |
| matter, IDN → CHE | 2 |
| matter, IDN → JPN | 2 |

## Agreement with Section 4.2 and among the repeats (Table S2; Fig. 3b)

Partner sets: vs. Section 4.2 0.70 (range 0.56–1.00); among repeats 0.66 (range 0.44–1.00).

| Coupling type | Component | Jaccard vs. 4.2 | Jaccard among | Match rate vs. 4.2 (%) | Match rate among (%) | Items in 4.2 / repeats |
|---|---|---|---|---|---|---|
| intracoupling | causes | 0.67 | 0.69 | 26 | 18 | 8 / 59 |
| intracoupling | effects | 0.85 | 0.82 | 47 | 50 | 8 / 93 |
| intracoupling | agents | 0.88 | 0.89 | 74 | 79 | 5 / 49 |
| pericoupling | causes | 0.52 | 0.72 | 23 | 26 | 3 / 30 |
| pericoupling | effects | 0.64 | 0.66 | 52 | 37 | 5 / 57 |
| pericoupling | agents | 0.90 | 0.87 | 62 | 55 | 3 / 36 |
| telecoupling | causes | 0.80 | 0.91 | 44 | 45 | 5 / 43 |
| telecoupling | effects | 0.82 | 0.91 | 43 | 46 | 12 / 104 |
| telecoupling | agents | 0.96 | 0.93 | 66 | 65 | 5 / 47 |

## Mean match rate among the repeats by cosine similarity threshold (Table S5)

| Coupling type | Component | 0.75 | 0.80 | 0.85 |
|---|---|---|---|---|
| intracoupling | causes | 48 | 18 | 7 |
| intracoupling | effects | 71 | 50 | 31 |
| intracoupling | agents | 90 | 79 | 50 |
| pericoupling | causes | 51 | 26 | 8 |
| pericoupling | effects | 68 | 37 | 12 |
| pericoupling | agents | 71 | 55 | 34 |
| telecoupling | causes | 73 | 45 | 20 |
| telecoupling | effects | 72 | 46 | 23 |
| telecoupling | agents | 81 | 65 | 39 |

## Recurrence of analytical points, clusters at similarity 0.80 (Table S4; Fig. 3c)

| Coupling type | Component | Points | 1–2 runs | 3–7 runs | 8–10 runs |
|---|---|---|---|---|---|
| intracoupling | causes | 38 | 33 | 5 | 0 |
| intracoupling | effects | 35 | 23 | 8 | 4 |
| intracoupling | agents | 9 | 2 | 4 | 3 |
| pericoupling | causes | 15 | 12 | 3 | 0 |
| pericoupling | effects | 25 | 18 | 7 | 0 |
| pericoupling | agents | 16 | 13 | 1 | 2 |
| telecoupling | causes | 19 | 15 | 2 | 2 |
| telecoupling | effects | 39 | 26 | 10 | 3 |
| telecoupling | agents | 15 | 11 | 2 | 2 |
| all | all | 211 | 153 | 42 | 16 |

Points made in eight or more runs (or, where there is none, the most frequent), with the item closest to the rest of its cluster (Table S4 Panel B):

| Coupling type | Component | Runs | Representative item |
|---|---|---|---|
| intracoupling | causes | 6 | Expected returns, agricultural employment, household livelihood needs, and domestic demand encourage cultivation and processing. Historical plantation expansion and forest loss were associated with palm oil prices. |
| intracoupling | effects | 9 | Indonesia: Forest conversion and plantation management can alter runoff and nutrient loading. Kais watershed modeling estimated 21% higher surface runoff and 144% higher total phosphorus following plantation establishment; these are modeled local outcomes. |
| intracoupling | effects | 8 | Indonesia—producing districts and households: Historical research finds faster poverty reduction, higher agricultural labor returns, and increased local public revenues associated with expansion. These benefits are not equivalent to a comprehensive net-welfare assessment. |
| intracoupling | effects | 8 | Indonesia—forest and plantation landscapes: Of old-growth forest loss during 2001–2019, approximately 3.09 million hectares eventually became oil palm plantations. This does not mean all Indonesian forest loss was caused by oil palm. |
| intracoupling | effects | 8 | Improvements are possible within existing plantations: a Sumatra tree-island experiment increased biodiversity and ecosystem functioning without a statistically significant landscape-scale yield decline. Plantation enrichment nevertheless does not replace rainforest protection. |
| intracoupling | agents | 10 | Plantation companies, mills, refiners, and biodiesel producers — Organize production, procurement, processing, investment, and market access. |
| intracoupling | agents | 10 | National and subnational authorities — Administer concessions, land rights, environmental protections, labor rules, export levies, and biodiesel support. |
| intracoupling | agents | 9 | Farmer organizations, certification bodies, researchers, and rights organizations — Provide collective representation, assistance, monitoring, and accountability. |
| pericoupling | causes | 6 | Processing, storage, ports, and maritime logistics enable shipments. Indonesian processing expansion is documented, but the infrastructure and costs specific to India-bound routes remain unverified. |
| pericoupling | effects | 7 | Indonesia, sending oil: Production-related water use and fertilizer pollution can enter the footprint associated with exports. |
| pericoupling | effects | 7 | Indonesia, sending oil: A share of production-related forest and habitat pressures may be attributed to Indian consumption through supply-chain accounting. The supplied evidence does not identify the additional forest loss caused by Indian demand alone. |
| pericoupling | agents | 9 | Indonesian growers and workers; Indian consumers — Participate in production and final demand. |
| pericoupling | agents | 8 | Indonesian exporters and Indian importers/processors — Arrange purchases, prices, sourcing, and logistics. |
| telecoupling | causes | 8 | International food, industrial, and biofuel demand, commodity prices, and expected export returns connect foreign consumption with Indonesian production decisions. |
| telecoupling | causes | 8 | Historical foreign bioenergy policies stimulated demand, while newer rules impose sourcing restrictions and documentation requirements. These are different policy mechanisms and should be analyzed separately. |
| telecoupling | effects | 10 | Indonesia: Export-linked production can connect distant consumption to forest loss, fragmentation, and biodiversity pressures. Destination-specific attribution requires spatially explicit sourcing information. |
| telecoupling | effects | 9 | Indonesia: Fertilizer-related pollution and water scarcity can form part of the production footprint attributed to distant consumption. Physical impacts remain location-specific. |
| telecoupling | effects | 8 | Indonesia and importing biofuel systems: Forest conversion and peat degradation can undermine intended climate benefits of palm-based biofuels. Outcomes depend on land-use history, rotation, and processing assumptions; they cannot be inferred from feedstock identity alone. |
| telecoupling | agents | 10 | Indonesian and importing-market authorities — Shape trade, bioenergy demand, environmental requirements, and enforcement. |
| telecoupling | agents | 10 | RSPO, certification bodies, producer organizations, NGOs, and research institutions — Develop standards, assess compliance, communicate impacts, and represent affected groups. |
