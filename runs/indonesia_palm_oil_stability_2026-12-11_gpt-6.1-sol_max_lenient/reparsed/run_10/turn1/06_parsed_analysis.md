# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "**Indonesia is the focal coupled human and natural system (CHANS).** This is a national-scale scoping analysis: findings from particular plantations, villages, or watersheds are not treated as national averages. Because the study period is unspecified, historical estimates and recent policy descriptions are kept distinct.\n\nFollowing Liu’s (2017) metacoupling framework, all three coupling types are relevant:\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, labor relations, land governance, and environmental change interact within Indonesia. These processes include domestic biodiesel demand—not just export production.\n- **Pericoupling:** Indonesia’s palm oil exports to **India** constitute a demonstrated interaction with an adjacent system. Under the supplied geographic convention, Indonesia and India share a maritime boundary; their trade is therefore classified here as pericoupling, despite its treatment as telecoupling in one supplied summary. Actual exports are documented independently of adjacency. [T1:4] [T1:W1]\n- **Telecoupling:** Exports connect Indonesian production landscapes to distant markets, including **China, Pakistan, and the European Union**. International standards, purchasing requirements, and commercial payments connect these systems in the reverse direction. [T1:2] [T1:4] [T1:W1]\n\n**Trade** is the principal category among Liu et al.’s (2013) telecoupling categories. Foreign investment and knowledge transfer may also matter, but their specific transactions need tracing before being treated as separately demonstrated categories.\n\n**Important accounting principle:** Environmental effects discussed at multiple scales are overlapping consequences of connected processes. They should not be added together as independent impacts.",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia",
        "human_subsystem": "Independent and contract smallholders, plantation workers, estate companies, mills, refiners, domestic consumers, government agencies, certification organizations, and customary landholders.",
        "natural_subsystem": "Oil palm plantations, remaining forests, peatlands, mineral soils, biodiversity, rivers, and other water resources.",
        "geographic_scope": "Indonesia nationally, with nested plantation, village, and watershed units. Sumatra and Kalimantan are major established production regions; Papua requires attention to distinct forest, governance, and land-rights conditions. [T1:2] [T1:W21]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesian plantations → domestic mills → refineries, domestic markets, and export ports.",
        "description": "Fresh fruit bunches, crude palm oil, and processed products move through domestic production networks. Indonesia’s processing expansion is an important historical part of this system. [T1:2]"
      },
      {
        "category": "matter",
        "direction": "Plantation fields → local drainage networks and rivers.",
        "description": "Runoff transports nutrients and sediments. The Kais watershed study models these transfers and their consequences; its results are catchment-specific, not national measurements. [T1:W10]"
      },
      {
        "category": "capital",
        "direction": "Domestic processors and buyers → growers and workers; exporters → plantation fund → biodiesel producers and replanting programs.",
        "description": "Payments, wages, export levies, subsidies, and reinvestment connect production with livelihoods and domestic energy policy. The supplied USDA report describes export-levy financing of biodiesel subsidies, research, and replanting. [T1:W22]"
      },
      {
        "category": "energy",
        "direction": "Indonesian biodiesel production → domestic transport and fuel users.",
        "description": "Energy embodied in palm-based biodiesel supplies domestic fuel demand. This connects plantation production with national energy policy. [T1:W22]"
      },
      {
        "category": "information",
        "direction": "Regulators, certification bodies, firms, and researchers ↔ mills and growers.",
        "description": "Standards, production records, training, and traceability information circulate domestically. Transmission is incomplete: a Sumatran study found low awareness of corporate zero-deforestation requirements among farmers and intermediaries. [T1:W16]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders and plantation workers**",
        "description": "Make cultivation, labor, investment, and livelihood decisions; independent and contract producers face different opportunities."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, dealers, mills, and refiners**",
        "description": "Determine sourcing arrangements, processing, employment conditions, and investment."
      },
      {
        "level": "governments / policymakers",
        "name": "**National and subnational authorities**",
        "description": "Administer concessions, land rights, environmental protections, labor rules, export levies, and biodiesel support."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, producer organizations, unions, universities, and rights organizations**",
        "description": "Facilitate certification, collective representation, monitoring, research, and dispute resolution."
      }
    ],
    "causes": {
      "economic": [
        "Expected returns, household livelihood needs, and domestic food and fuel demand motivate cultivation and processing. Historical industrial expansion and forest loss were correlated with palm oil prices. [T1:W5]",
        "Domestic demand is substantial: the supplied Trase analysis reports domestic consumption equivalent to approximately 53% of production in 2024. This is a volume share, not a deforestation attribution. [T1:W1]"
      ],
      "political / institutional": [
        "Concession allocation, tenure recognition, enforcement, and certification influence who controls land and benefits from production. A West Kalimantan investigation illustrates failures to protect community rights; it does not establish national prevalence. [T1:W20]",
        "Biodiesel mandates and levy-funded subsidies create domestic demand and financing connections. [T1:W22]"
      ],
      "technological / infrastructural": [
        "Mills, refining capacity, transport infrastructure, and replanting technologies enable production and commercialization. Processing capacity expanded substantially during the historical export boom. [T1:2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** A district-level study covering 2002–2015 estimated that a ten-percentage-point increase in oil palm’s cultivated land share corresponded to approximately six percentage points faster poverty reduction. Higher agricultural labor returns were a principal mechanism. This is a historical econometric estimate, not a forecast for every community. [T1:W4]"
      ],
      "ecological / biological": [
        "**Indonesia:** Expansion has replaced and fragmented forests. A satellite-based study estimated that approximately 3.09 million hectares of forest loss during 2001–2019 ultimately became oil palm plantations. This should not be confused with total Indonesian forest loss. [T1:W5]",
        "**Indonesia:** Improvement within existing plantations is possible. A five-year tree-island experiment increased biodiversity and ecosystem functioning without reducing landscape-scale oil palm yield, but did not demonstrate that plantation restoration can replace forest protection. [T1:W11]"
      ],
      "cultural / social / demographic": [
        "**Indonesia:** Welfare gains coexist with land conflict, insecure employment, and worker hardship. Regional worker surveys and detailed rights investigations document these problems, but are not representative estimates for the entire industry. [T1:W18] [T1:W20]",
        "**Indonesia:** Certification benefits vary with prior livelihoods: poverty improvements were associated with certification in previously market-oriented villages, but comparable benefits were absent in previously subsistence-oriented villages. [T1:W14]"
      ],
      "hydrological": [
        "**Indonesia:** Forest conversion and plantation management can alter runoff and nutrient loading. Kais watershed modeling estimated 21% higher surface runoff and 144% higher total phosphorus following plantation establishment; these are modeled local outcomes. [T1:W10]"
      ],
      "climatic / atmospheric": [
        "**Indonesia:** Forest conversion, peat drainage, fires, and production processes generate emissions. Biodiesel performance depends strongly on land-use history: a Jambi-based lifecycle assessment found high emissions for first-rotation plantations replacing forest, while subsequent rotations or production on previously degraded land could perform differently. [T1:W8]",
        "**Indonesia:** Wetland emissions continue beyond the year of clearing. Regional peatland and mangrove totals, however, cover multiple land uses and must not be attributed entirely to palm oil. [T1:W9]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia — palm oil",
        "human_subsystem": "Growers, mills, refiners, exporters, and export authorities.",
        "natural_subsystem": "Plantation–forest–peatland mosaics and production watersheds.",
        "geographic_scope": "Indonesia; the districts supplying India remain to be identified."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm oil",
        "human_subsystem": "Importers, processors, industrial users, and consumers.",
        "natural_subsystem": "Agricultural landscapes, soils, and water resources connected to India’s vegetable-oil system; ecological responses to imports are unquantified.",
        "geographic_scope": "India, maritime-adjacent to Indonesia under the supplied classification."
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — commercial payments",
        "human_subsystem": "Indian buyers and financial intermediaries.",
        "natural_subsystem": "Domestic agricultural land and water resources indirectly connected through procurement decisions.",
        "geographic_scope": "India; buyer locations and payment routes are unspecified."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia — commercial receipts",
        "human_subsystem": "Indonesian exporters and upstream suppliers receiving trade-related revenue.",
        "natural_subsystem": "Production landscapes potentially affected by subsequent reinvestment.",
        "geographic_scope": "Indonesian export and sourcing regions.",
        "the_regional_passage_discusses_southeast_asian_trade_and_investment,_but_does_not_identify_sufficiently_specific_bilateral_flows_to_establish_additional_neighboring-country_relationships_here._[t1": "7]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India.",
        "description": "Palm oil and products. The supplied Trase analysis identifies India as Indonesia’s largest foreign market in 2024, but the supplied summary provides no bilateral tonnage. [T1:W1]"
      },
      {
        "category": "capital",
        "direction": "Indian buyers → Indonesian sellers.",
        "description": "Commercial payments associated with imports; values, financing arrangements, and upstream distribution require measurement. Resource and emissions footprints can be allocated to this commodity flow. **Grey water is an estimated pollution-assimilation requirement, not polluted water physically shipped to India; embodied emissions are likewise accounting attributes rather than cargo.** India-specific allocations are not supplied. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian exporters and Indian importers/processors**",
        "description": "Arrange purchases, logistics, pricing, and product specifications."
      },
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and Indian consumers**",
        "description": "Participate through production decisions and consumption demand."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian trade and plantation-fund authorities**",
        "description": "Influence export conditions and domestic feedstock allocation; the relevant Indian policy measures need identification for the chosen period."
      }
    ],
    "causes": {
      "economic": [
        "Indian food and industrial demand creates a major market for Indonesian production. [T1:4] [T1:W1]"
      ],
      "political / institutional": [
        "Indonesian export levies and domestic biodiesel priorities can influence export availability. Their India-specific effects have not been quantified in the supplied evidence. [T1:W22]"
      ],
      "technological / infrastructural": [
        "Transport, storage, and processing systems enable the documented exchange. Specific routes, capacities, and bottlenecks remain unverified."
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Access to a major market generates commercial revenue, although its distribution among companies, growers, workers, and government is unresolved.",
        "**India:** Imports provide vegetable-oil supplies. Effects on consumer prices, domestic producers, and import dependence require destination-specific analysis."
      ],
      "ecological / biological": [
        "**Indonesia:** Indian demand participates in the broader market conditions connecting production with forest conversion and fragmentation. The share attributable to India cannot be inferred from national deforestation totals. [T1:1] [T1:4]",
        "**India:** Reduced domestic land requirements are a possible consequence of importing oil, not a demonstrated land-conservation outcome in the supplied sources."
      ],
      "hydrological": [
        "**Indonesian sourcing regions:** Production-related water pollution and seasonal scarcity may be attributed partly to Indian consumption through footprint accounting. Actual attribution requires supplier locations and relevant water-use and pollution intensities. [T1:1]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — palm oil",
        "human_subsystem": "Growers, plantation companies, mills, processors, and exporters.",
        "natural_subsystem": "Production landscapes, forests, peatlands, biodiversity, and watersheds.",
        "geographic_scope": "Indonesia, with destination-linked sourcing districts still to be established."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and information",
        "human_subsystem": "Exporters, upstream suppliers, certification participants, and public authorities.",
        "natural_subsystem": "Landscapes affected by investment, sourcing, and management decisions.",
        "geographic_scope": "Indonesian production and processing regions."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm oil",
        "human_subsystem": "Importers, processors, industrial users, and consumers.",
        "natural_subsystem": "Domestic agricultural landscapes and land and water resources associated with vegetable-oil supply; import-related changes are not quantified.",
        "geographic_scope": "China; destination provinces and end uses are unspecified. China’s role is supported by both historical literature and the supplied trade analysis. [T1:2] [T1:W1]"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — commercial payments",
        "human_subsystem": "Purchasing firms and financial intermediaries.",
        "natural_subsystem": "Agricultural land and water resources indirectly connected through sourcing decisions.",
        "geographic_scope": "China; financial routes are unmeasured."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm oil",
        "human_subsystem": "Importers, processors, and consumers.",
        "natural_subsystem": "Agricultural landscapes and domestic oilseed-related land and water resources; responses to imports are unmeasured.",
        "geographic_scope": "Pakistan. The supplied analysis reports that it overtook China as Indonesia’s second-largest foreign market in 2024. [T1:W1]"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — commercial payments",
        "human_subsystem": "Buyers and financial intermediaries.",
        "natural_subsystem": "Domestic agricultural resources indirectly connected through procurement.",
        "geographic_scope": "Pakistan; buyer locations and payment routes require tracing."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — palm oil",
        "human_subsystem": "Importers, food and industrial manufacturers, biofuel users, and consumers.",
        "natural_subsystem": "European agricultural ecosystems and resources potentially affected by product substitution; these responses are not quantified.",
        "geographic_scope": "EU member states, which should be disaggregated where data permit. [T1:4] [T1:W1]"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments and purchasing requirements",
        "human_subsystem": "Importers, operators, regulators, and standards-related organizations.",
        "natural_subsystem": "Agricultural and climate-related environmental conditions connected to European consumption and energy policy.",
        "geographic_scope": "EU jurisdictions and importing businesses. [T1:W25]"
      },
      {
        "role": "spillover",
        "name": "Malaysian palm-producing landscapes — candidate, not demonstrated",
        "human_subsystem": "Competing growers, plantation workers, mills, exporters, and land-governance authorities.",
        "natural_subsystem": "Plantation mosaics, remaining forests, peatlands, and catchments potentially affected if procurement changes alter production incentives.",
        "geographic_scope": "Malaysia, provisionally disaggregated into Peninsular Malaysia, Sabah, and Sarawak.",
        "description": "Malaysia is a plausible third-party system because it is a major co-producer, but the supplied evidence does **not** establish an Indonesia-driven change in Malaysian production or clearing. [T1:W7] Its adjacency to Indonesia does not prevent a spillover role in a distant Indonesia–importer interaction: *spillover* describes the indirect role, not distance alone."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, and EU markets.",
        "description": "Palm oil and products used in food, industrial applications, and—in relevant markets—biofuels. Destination-specific product composition and quantities require customs data. [T1:4] [T1:W1]"
      },
      {
        "category": "capital",
        "direction": "Distant buyers → Indonesian exporters and supply-chain firms.",
        "description": "Commercial revenue, with subsequent domestic distribution through procurement, wages, investment, and levies. Reverse payments are inferred from trade; bilateral financial measurements are absent."
      },
      {
        "category": "information",
        "direction": "EU authorities and operators → Indonesian suppliers; Indonesian suppliers → EU customers.",
        "description": "Regulatory and purchasing requirements move toward suppliers, while production-location and due-diligence information are requested in return. EUDR obligations generally apply to EU operators; overseas suppliers may need to provide information rather than automatically having identical direct obligations. Requirements are not proof that exchanges or environmental improvements have occurred. [T1:W25]"
      },
      {
        "category": "information",
        "direction": "Changes in distant procurement and market signals → Malaysian producers.",
        "description": "A hypothesized indirect channel through which Indonesia-related sourcing changes could influence a competing producer. Neither its magnitude nor its environmental consequences are established. For these commodity flows, embodied emissions and water footprints should be recorded as **consumption-based attributes**, separately from physical atmospheric transport or actual water transfers. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian producers and workers; distant consumers**",
        "description": "Make livelihood, production, and consumption decisions."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Exporters, multinational traders, importers, manufacturers, and financiers**",
        "description": "Connect production with distant demand and determine purchasing conditions."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian authorities and importing-market policymakers**",
        "description": "Influence export incentives, bioenergy demand, legality requirements, and due diligence."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, certification bodies, producer organizations, researchers, and advocacy organizations**",
        "description": "Develop standards, verify practices, communicate knowledge, and scrutinize outcomes."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Malaysian producers and exporters**",
        "description": "Potential indirect responders; their spillover response remains a research hypothesis."
      }
    ],
    "causes": {
      "economic": [
        "Distant food, cosmetic, industrial, and biofuel demand links Indonesian production to global commodity markets. [T1:4]"
      ],
      "political / institutional": [
        "Historical foreign bioenergy policies stimulated vegetable-oil demand, while deforestation-related purchasing rules seek to alter sourcing conditions. These policies can exert different—and potentially opposing—pressures. [T1:4] [T1:W25]",
        "Indonesian export and biodiesel policies influence the quantity available to foreign markets. [T1:W22]"
      ],
      "technological / infrastructural": [
        "Processing capacity enables product exports, while traceability systems are needed to connect products to production locations. The existence of a standard does not establish effective communication to farmers. [T1:2] [T1:W16]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Exports create revenue and market opportunities, but aggregate earnings do not reveal how benefits are distributed upstream.",
        "**China, Pakistan, and EU receiving systems:** Imports support food and industrial uses; the supplied sources do not quantify their consumer surplus or net welfare effects.",
        "**Malaysia, candidate spillover system:** Procurement changes could affect market opportunities and production incentives; no realized effect is demonstrated."
      ],
      "ecological / biological": [
        "**Indonesia:** Consumption-linked production connects distant markets with forest loss and fragmentation. Historical certification evaluations found reduced deforestation within participating plantations, but no detected causal effect on peatland clearing or active fires. [T1:1] [T1:W13]",
        "**Malaysia, candidate spillover system:** Additional habitat pressure is possible if redirected demand encourages expansion. It is not an observed consequence established here."
      ],
      "cultural / social / demographic": [
        "**Indonesia:** Access to certification-linked markets is uneven. A study covering Sumatra and Kalimantan found independent smallholders supplied approximately one-third of regional production but only 7% of certified-mill inputs. Importantly, it found no evidence that mills actively expelled independent suppliers after certification. [T1:W15]"
      ],
      "hydrological": [
        "**Indonesian sourcing regions:** Water scarcity and pollution burdens can be connected to foreign consumption through spatial footprint accounting. They remain local physical impacts, not water pollution transported inside the exported oil. [T1:1] [T1:4]"
      ],
      "climatic / atmospheric": [
        "**Indonesia:** Production and land-use emissions form part of exported products’ climate footprints.",
        "**EU biofuel users:** Intended mitigation benefits depend on plantation history, peat status, management, and accounting boundaries. They cannot be inferred from biodiesel use alone. [T1:W8]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Demand from India through pericoupling and from China, Pakistan, and the EU through telecoupling can strengthen domestic production incentives. Historical price–expansion associations and modeled increases in land rents show why higher profitability can increase land pressure, although destination-specific causal magnitudes remain unresolved. [T1:W5] [T1:W12]",
    "**Spatial tradeoffs:** Importing systems obtain useful commodities, while Indonesian communities experience uneven combinations of employment, income, forest loss, water impacts, and land conflict. National income gains therefore cannot establish sustainability for every producing community or ecosystem. [T1:W4] [T1:W10] [T1:W20]",
    "**Feedback loops:** Export levies finance domestic biodiesel support; stronger domestic demand can reduce export availability, potentially weakening the levy base supporting those subsidies. The supplied USDA report and fiscal study identify financing pressures, but their forecasts and dynamic associations should not be interpreted as a fully established causal cycle. [T1:W22] [T1:W23]",
    "**Spillover effects:** International certification can influence clearing beyond certified supply areas through company relationships and local markets. A review reports spatially heterogeneous positive and negative effects in Kalimantan, with an insignificant net total effect at the assessed scale. Reduced clearing inside certified areas is therefore insufficient evidence of an equivalent reduction across the wider landscape. [T1:5]"
  ],
  "research_gaps": [
    "**Specify the period, spatial units, and sustainability objectives.** Which years and provinces are central? Is the priority poverty reduction, labor rights, biodiversity, climate, water, or a joint assessment? These choices determine appropriate boundaries, indicators, and counterfactuals.",
    "**Trace destination-specific supply chains and financial distribution.** Connect customs product codes and destinations to exporters, mills, plantations, and smallholders. Separate domestic consumption from exports and investigate who receives the resulting revenue. BPS provides an official production and trade baseline, but its catalog description is not an impact evaluation. [T1:W2]",
    "**Improve land-use and footprint attribution.** Distinguish total forest loss from oil-palm-associated loss, immediate conversion from delayed establishment, and emissions from new clearing from continuing peat emissions. Consumption-linked footprints allocating historical loss over time are not interchangeable with annual clearing figures. [T1:W6] [T1:W1]",
    "**Evaluate policies with counterfactual and distributional analysis.** Compare similar certified and uncertified producers, independent and contract smallholders, workers, and customary landholders. Combine household and worker evidence with spatial analysis; do not assume certification, yield improvement, or higher exports automatically delivers equitable conservation benefits. [T1:6] [T1:W12] [T1:W14]",
    "**Test spillovers and strengthen flow-based governance.** Verify Malaysian competitive responses, changes outside certified supply areas, and substitution toward other vegetable oils. Governance should connect importers, traders, mills, producers, and public authorities—for example, pairing traceability requirements with smallholder support, tenure safeguards, and enforceable forest and peat protections. IUCN cautions that indiscriminate substitution with lower-yielding oils can shift rather than eliminate biodiversity pressures. [T1:W7]"
  ],
  "evidence_coverage_note": "**Strongest evidence:** Multiple sources support the connection between market-oriented palm oil production and Indonesian land-use pressures, while separate studies document welfare gains, climate consequences, and water impacts. These sources are complementary, not a single unified estimate of damage caused by exports. [T1:1] [T1:W4] [T1:W5] [T1:W8] [T1:W10]\n\n**Limited destination-specific evidence:** India’s trading role and the distant-market destinations are supported, but bilateral quantities, mill-level sourcing, payment distribution, and importer-specific environmental footprints are largely missing from the supplied material. Malaysia’s importance as a co-producer supports considering it, not asserting a demonstrated spillover effect. [T1:4] [T1:W1] [T1:W7]\n\n**Evidence limitations:** Several Rulli passages are summaries from the same paper, not independent corroboration; the first passage is also truncated. Historical certification findings should not be generalized automatically to later standards. Regulatory guidance establishes requirements, and the 2026 USDA report includes forecasts—not demonstrated environmental outcomes. [T1:1] [T1:4] [T1:7] [T1:W13] [T1:W22] [T1:W25]\n\n**Inferred without direct measurement:** Reverse commercial payment flows, possible reductions in importing-country land demand, and Malaysia’s response to procurement changes are analytical mechanisms rather than measured findings here. They are explicitly identified as unquantified or hypothetical and require transaction, spatial, and counterfactual evidence.",
  "raw_text": "## 1. Coupling Classification\n\n**Indonesia is the focal coupled human and natural system (CHANS).** This is a national-scale scoping analysis: findings from particular plantations, villages, or watersheds are not treated as national averages. Because the study period is unspecified, historical estimates and recent policy descriptions are kept distinct.\n\nFollowing Liu’s (2017) metacoupling framework, all three coupling types are relevant:\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, labor relations, land governance, and environmental change interact within Indonesia. These processes include domestic biodiesel demand—not just export production.\n- **Pericoupling:** Indonesia’s palm oil exports to **India** constitute a demonstrated interaction with an adjacent system. Under the supplied geographic convention, Indonesia and India share a maritime boundary; their trade is therefore classified here as pericoupling, despite its treatment as telecoupling in one supplied summary. Actual exports are documented independently of adjacency. [T1:4] [T1:W1]\n- **Telecoupling:** Exports connect Indonesian production landscapes to distant markets, including **China, Pakistan, and the European Union**. International standards, purchasing requirements, and commercial payments connect these systems in the reverse direction. [T1:2] [T1:4] [T1:W1]\n\n**Trade** is the principal category among Liu et al.’s (2013) telecoupling categories. Foreign investment and knowledge transfer may also matter, but their specific transactions need tracing before being treated as separately demonstrated categories.\n\n**Important accounting principle:** Environmental effects discussed at multiple scales are overlapping consequences of connected processes. They should not be added together as independent impacts.\n\n## 2. Intracoupling Analysis — Within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia**\n- **Human subsystem:** Independent and contract smallholders, plantation workers, estate companies, mills, refiners, domestic consumers, government agencies, certification organizations, and customary landholders.\n- **Natural subsystem:** Oil palm plantations, remaining forests, peatlands, mineral soils, biodiversity, rivers, and other water resources.\n- **Geographic scope:** Indonesia nationally, with nested plantation, village, and watershed units. Sumatra and Kalimantan are major established production regions; Papua requires attention to distinct forest, governance, and land-rights conditions. [T1:2] [T1:W21]\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesian plantations → domestic mills → refineries, domestic markets, and export ports.\n- **Description:** Fresh fruit bunches, crude palm oil, and processed products move through domestic production networks. Indonesia’s processing expansion is an important historical part of this system. [T1:2]\n\n**Matter Flow**\n- **Direction:** Plantation fields → local drainage networks and rivers.\n- **Description:** Runoff transports nutrients and sediments. The Kais watershed study models these transfers and their consequences; its results are catchment-specific, not national measurements. [T1:W10]\n\n**Capital Flow**\n- **Direction:** Domestic processors and buyers → growers and workers; exporters → plantation fund → biodiesel producers and replanting programs.\n- **Description:** Payments, wages, export levies, subsidies, and reinvestment connect production with livelihoods and domestic energy policy. The supplied USDA report describes export-levy financing of biodiesel subsidies, research, and replanting. [T1:W22]\n\n**Energy Flow**\n- **Direction:** Indonesian biodiesel production → domestic transport and fuel users.\n- **Description:** Energy embodied in palm-based biodiesel supplies domestic fuel demand. This connects plantation production with national energy policy. [T1:W22]\n\n**Information Flow**\n- **Direction:** Regulators, certification bodies, firms, and researchers ↔ mills and growers.\n- **Description:** Standards, production records, training, and traceability information circulate domestically. Transmission is incomplete: a Sumatran study found low awareness of corporate zero-deforestation requirements among farmers and intermediaries. [T1:W16]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders and plantation workers:** Make cultivation, labor, investment, and livelihood decisions; independent and contract producers face different opportunities.\n- [Firms / traders / corporations] **Plantation companies, dealers, mills, and refiners:** Determine sourcing arrangements, processing, employment conditions, and investment.\n- [Governments / policymakers] **National and subnational authorities:** Administer concessions, land rights, environmental protections, labor rules, export levies, and biodiesel support.\n- [Organizations / NGOs] **RSPO, producer organizations, unions, universities, and rights organizations:** Facilitate certification, collective representation, monitoring, research, and dispute resolution.\n\nOil palms are treated here as managed biological resources—not automatically as non-human agents. The supplied evidence does not identify a particular organism actively mediating the coupling strongly enough to warrant that classification.\n\n### 2.4 Causes\n\n**Economic**\n- Expected returns, household livelihood needs, and domestic food and fuel demand motivate cultivation and processing. Historical industrial expansion and forest loss were correlated with palm oil prices. [T1:W5]\n- Domestic demand is substantial: the supplied Trase analysis reports domestic consumption equivalent to approximately 53% of production in 2024. This is a volume share, not a deforestation attribution. [T1:W1]\n\n**Political / Institutional**\n- Concession allocation, tenure recognition, enforcement, and certification influence who controls land and benefits from production. A West Kalimantan investigation illustrates failures to protect community rights; it does not establish national prevalence. [T1:W20]\n- Biodiesel mandates and levy-funded subsidies create domestic demand and financing connections. [T1:W22]\n\n**Technological / Infrastructural**\n- Mills, refining capacity, transport infrastructure, and replanting technologies enable production and commercialization. Processing capacity expanded substantially during the historical export boom. [T1:2]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia:** A district-level study covering 2002–2015 estimated that a ten-percentage-point increase in oil palm’s cultivated land share corresponded to approximately six percentage points faster poverty reduction. Higher agricultural labor returns were a principal mechanism. This is a historical econometric estimate, not a forecast for every community. [T1:W4]\n\n**Ecological / Biological**\n- **Indonesia:** Expansion has replaced and fragmented forests. A satellite-based study estimated that approximately 3.09 million hectares of forest loss during 2001–2019 ultimately became oil palm plantations. This should not be confused with total Indonesian forest loss. [T1:W5]\n- **Indonesia:** Improvement within existing plantations is possible. A five-year tree-island experiment increased biodiversity and ecosystem functioning without reducing landscape-scale oil palm yield, but did not demonstrate that plantation restoration can replace forest protection. [T1:W11]\n\n**Cultural / Social / Demographic**\n- **Indonesia:** Welfare gains coexist with land conflict, insecure employment, and worker hardship. Regional worker surveys and detailed rights investigations document these problems, but are not representative estimates for the entire industry. [T1:W18] [T1:W20]\n- **Indonesia:** Certification benefits vary with prior livelihoods: poverty improvements were associated with certification in previously market-oriented villages, but comparable benefits were absent in previously subsistence-oriented villages. [T1:W14]\n\n**Hydrological**\n- **Indonesia:** Forest conversion and plantation management can alter runoff and nutrient loading. Kais watershed modeling estimated 21% higher surface runoff and 144% higher total phosphorus following plantation establishment; these are modeled local outcomes. [T1:W10]\n\n**Climatic / Atmospheric**\n- **Indonesia:** Forest conversion, peat drainage, fires, and production processes generate emissions. Biodiesel performance depends strongly on land-use history: a Jambi-based lifecycle assessment found high emissions for first-rotation plantations replacing forest, while subsequent rotations or production on previously degraded land could perform differently. [T1:W8]\n- **Indonesia:** Wetland emissions continue beyond the year of clearing. Regional peatland and mangrove totals, however, cover multiple land uses and must not be attributed entirely to palm oil. [T1:W9]\n\n## 3. Pericoupling Analysis — Indonesia–India\n\n### 3.1 Systems Identification\n\nThe commodity flow is documented. Reverse commercial payments are economically implied by trade, but bilateral payment data were not supplied.\n\n**Sending System (adjacent): Indonesia — palm oil**\n- **Human subsystem:** Growers, mills, refiners, exporters, and export authorities.\n- **Natural subsystem:** Plantation–forest–peatland mosaics and production watersheds.\n- **Geographic scope:** Indonesia; the districts supplying India remain to be identified.\n\n**Receiving System (adjacent): India — palm oil**\n- **Human subsystem:** Importers, processors, industrial users, and consumers.\n- **Natural subsystem:** Agricultural landscapes, soils, and water resources connected to India’s vegetable-oil system; ecological responses to imports are unquantified.\n- **Geographic scope:** India, maritime-adjacent to Indonesia under the supplied classification.\n\n**Sending System (adjacent): India — commercial payments**\n- **Human subsystem:** Indian buyers and financial intermediaries.\n- **Natural subsystem:** Domestic agricultural land and water resources indirectly connected through procurement decisions.\n- **Geographic scope:** India; buyer locations and payment routes are unspecified.\n\n**Receiving System (adjacent): Indonesia — commercial receipts**\n- **Human subsystem:** Indonesian exporters and upstream suppliers receiving trade-related revenue.\n- **Natural subsystem:** Production landscapes potentially affected by subsequent reinvestment.\n- **Geographic scope:** Indonesian export and sourcing regions.\n\nThe regional passage discusses Southeast Asian trade and investment, but does not identify sufficiently specific bilateral flows to establish additional neighboring-country relationships here. [T1:7]\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India.\n- **Description:** Palm oil and products. The supplied Trase analysis identifies India as Indonesia’s largest foreign market in 2024, but the supplied summary provides no bilateral tonnage. [T1:W1]\n\n**Capital Flow**\n- **Direction:** Indian buyers → Indonesian sellers.\n- **Description:** Commercial payments associated with imports; values, financing arrangements, and upstream distribution require measurement.\n\nResource and emissions footprints can be allocated to this commodity flow. **Grey water is an estimated pollution-assimilation requirement, not polluted water physically shipped to India; embodied emissions are likewise accounting attributes rather than cargo.** India-specific allocations are not supplied. [T1:1] [T1:4]\n\n### 3.3 Agents\n\n- [Firms / traders / corporations] **Indonesian exporters and Indian importers/processors:** Arrange purchases, logistics, pricing, and product specifications.\n- [Individuals / households] **Indonesian growers and Indian consumers:** Participate through production decisions and consumption demand.\n- [Governments / policymakers] **Indonesian trade and plantation-fund authorities:** Influence export conditions and domestic feedstock allocation; the relevant Indian policy measures need identification for the chosen period.\n\n### 3.4 Causes\n\n**Economic**\n- Indian food and industrial demand creates a major market for Indonesian production. [T1:4] [T1:W1]\n\n**Political / Institutional**\n- Indonesian export levies and domestic biodiesel priorities can influence export availability. Their India-specific effects have not been quantified in the supplied evidence. [T1:W22]\n\n**Technological / Infrastructural**\n- Transport, storage, and processing systems enable the documented exchange. Specific routes, capacities, and bottlenecks remain unverified.\n\n### 3.5 Effects\n\n**Economic**\n- **Indonesia:** Access to a major market generates commercial revenue, although its distribution among companies, growers, workers, and government is unresolved.\n- **India:** Imports provide vegetable-oil supplies. Effects on consumer prices, domestic producers, and import dependence require destination-specific analysis.\n\n**Ecological / Biological**\n- **Indonesia:** Indian demand participates in the broader market conditions connecting production with forest conversion and fragmentation. The share attributable to India cannot be inferred from national deforestation totals. [T1:1] [T1:4]\n- **India:** Reduced domestic land requirements are a possible consequence of importing oil, not a demonstrated land-conservation outcome in the supplied sources.\n\n**Hydrological**\n- **Indonesian sourcing regions:** Production-related water pollution and seasonal scarcity may be attributed partly to Indian consumption through footprint accounting. Actual attribution requires supplier locations and relevant water-use and pollution intensities. [T1:1]\n\n## 4. Telecoupling Analysis — Distant Markets\n\n### 4.1 Systems Identification\n\nChina, Pakistan, and the EU are the core distant markets identified here. System roles change with the flow: oil moves outward, while payments and purchasing requirements move toward Indonesia.\n\n**Sending System (distant): Indonesia — palm oil**\n- **Human subsystem:** Growers, plantation companies, mills, processors, and exporters.\n- **Natural subsystem:** Production landscapes, forests, peatlands, biodiversity, and watersheds.\n- **Geographic scope:** Indonesia, with destination-linked sourcing districts still to be established.\n\n**Receiving System (distant): Indonesia — payments and information**\n- **Human subsystem:** Exporters, upstream suppliers, certification participants, and public authorities.\n- **Natural subsystem:** Landscapes affected by investment, sourcing, and management decisions.\n- **Geographic scope:** Indonesian production and processing regions.\n\n**Receiving System (distant): China — palm oil**\n- **Human subsystem:** Importers, processors, industrial users, and consumers.\n- **Natural subsystem:** Domestic agricultural landscapes and land and water resources associated with vegetable-oil supply; import-related changes are not quantified.\n- **Geographic scope:** China; destination provinces and end uses are unspecified. China’s role is supported by both historical literature and the supplied trade analysis. [T1:2] [T1:W1]\n\n**Sending System (distant): China — commercial payments**\n- **Human subsystem:** Purchasing firms and financial intermediaries.\n- **Natural subsystem:** Agricultural land and water resources indirectly connected through sourcing decisions.\n- **Geographic scope:** China; financial routes are unmeasured.\n\n**Receiving System (distant): Pakistan — palm oil**\n- **Human subsystem:** Importers, processors, and consumers.\n- **Natural subsystem:** Agricultural landscapes and domestic oilseed-related land and water resources; responses to imports are unmeasured.\n- **Geographic scope:** Pakistan. The supplied analysis reports that it overtook China as Indonesia’s second-largest foreign market in 2024. [T1:W1]\n\n**Sending System (distant): Pakistan — commercial payments**\n- **Human subsystem:** Buyers and financial intermediaries.\n- **Natural subsystem:** Domestic agricultural resources indirectly connected through procurement.\n- **Geographic scope:** Pakistan; buyer locations and payment routes require tracing.\n\n**Receiving System (distant): European Union — palm oil**\n- **Human subsystem:** Importers, food and industrial manufacturers, biofuel users, and consumers.\n- **Natural subsystem:** European agricultural ecosystems and resources potentially affected by product substitution; these responses are not quantified.\n- **Geographic scope:** EU member states, which should be disaggregated where data permit. [T1:4] [T1:W1]\n\n**Sending System (distant): European Union — payments and purchasing requirements**\n- **Human subsystem:** Importers, operators, regulators, and standards-related organizations.\n- **Natural subsystem:** Agricultural and climate-related environmental conditions connected to European consumption and energy policy.\n- **Geographic scope:** EU jurisdictions and importing businesses. [T1:W25]\n\n**Spillover System: Malaysian palm-producing landscapes — candidate, not demonstrated**\n- **Human subsystem:** Competing growers, plantation workers, mills, exporters, and land-governance authorities.\n- **Natural subsystem:** Plantation mosaics, remaining forests, peatlands, and catchments potentially affected if procurement changes alter production incentives.\n- **Geographic scope:** Malaysia, provisionally disaggregated into Peninsular Malaysia, Sabah, and Sarawak.\n\nMalaysia is a plausible third-party system because it is a major co-producer, but the supplied evidence does **not** establish an Indonesia-driven change in Malaysian production or clearing. [T1:W7] Its adjacency to Indonesia does not prevent a spillover role in a distant Indonesia–importer interaction: *spillover* describes the indirect role, not distance alone.\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, and EU markets.\n- **Description:** Palm oil and products used in food, industrial applications, and—in relevant markets—biofuels. Destination-specific product composition and quantities require customs data. [T1:4] [T1:W1]\n\n**Capital Flow**\n- **Direction:** Distant buyers → Indonesian exporters and supply-chain firms.\n- **Description:** Commercial revenue, with subsequent domestic distribution through procurement, wages, investment, and levies. Reverse payments are inferred from trade; bilateral financial measurements are absent.\n\n**Information Flow**\n- **Direction:** EU authorities and operators → Indonesian suppliers; Indonesian suppliers → EU customers.\n- **Description:** Regulatory and purchasing requirements move toward suppliers, while production-location and due-diligence information are requested in return. EUDR obligations generally apply to EU operators; overseas suppliers may need to provide information rather than automatically having identical direct obligations. Requirements are not proof that exchanges or environmental improvements have occurred. [T1:W25]\n\n**Information Flow**\n- **Direction:** Changes in distant procurement and market signals → Malaysian producers.\n- **Description:** A hypothesized indirect channel through which Indonesia-related sourcing changes could influence a competing producer. Neither its magnitude nor its environmental consequences are established.\n\nFor these commodity flows, embodied emissions and water footprints should be recorded as **consumption-based attributes**, separately from physical atmospheric transport or actual water transfers. [T1:1] [T1:4]\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian producers and workers; distant consumers:** Make livelihood, production, and consumption decisions.\n- [Firms / traders / corporations] **Exporters, multinational traders, importers, manufacturers, and financiers:** Connect production with distant demand and determine purchasing conditions.\n- [Governments / policymakers] **Indonesian authorities and importing-market policymakers:** Influence export incentives, bioenergy demand, legality requirements, and due diligence.\n- [Organizations / NGOs] **RSPO, certification bodies, producer organizations, researchers, and advocacy organizations:** Develop standards, verify practices, communicate knowledge, and scrutinize outcomes.\n- [Firms / traders / corporations] **Malaysian producers and exporters:** Potential indirect responders; their spillover response remains a research hypothesis.\n\n### 4.4 Causes\n\n**Economic**\n- Distant food, cosmetic, industrial, and biofuel demand links Indonesian production to global commodity markets. [T1:4]\n\n**Political / Institutional**\n- Historical foreign bioenergy policies stimulated vegetable-oil demand, while deforestation-related purchasing rules seek to alter sourcing conditions. These policies can exert different—and potentially opposing—pressures. [T1:4] [T1:W25]\n- Indonesian export and biodiesel policies influence the quantity available to foreign markets. [T1:W22]\n\n**Technological / Infrastructural**\n- Processing capacity enables product exports, while traceability systems are needed to connect products to production locations. The existence of a standard does not establish effective communication to farmers. [T1:2] [T1:W16]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia:** Exports create revenue and market opportunities, but aggregate earnings do not reveal how benefits are distributed upstream.\n- **China, Pakistan, and EU receiving systems:** Imports support food and industrial uses; the supplied sources do not quantify their consumer surplus or net welfare effects.\n- **Malaysia, candidate spillover system:** Procurement changes could affect market opportunities and production incentives; no realized effect is demonstrated.\n\n**Ecological / Biological**\n- **Indonesia:** Consumption-linked production connects distant markets with forest loss and fragmentation. Historical certification evaluations found reduced deforestation within participating plantations, but no detected causal effect on peatland clearing or active fires. [T1:1] [T1:W13]\n- **Malaysia, candidate spillover system:** Additional habitat pressure is possible if redirected demand encourages expansion. It is not an observed consequence established here.\n\n**Cultural / Social / Demographic**\n- **Indonesia:** Access to certification-linked markets is uneven. A study covering Sumatra and Kalimantan found independent smallholders supplied approximately one-third of regional production but only 7% of certified-mill inputs. Importantly, it found no evidence that mills actively expelled independent suppliers after certification. [T1:W15]\n\n**Hydrological**\n- **Indonesian sourcing regions:** Water scarcity and pollution burdens can be connected to foreign consumption through spatial footprint accounting. They remain local physical impacts, not water pollution transported inside the exported oil. [T1:1] [T1:4]\n\n**Climatic / Atmospheric**\n- **Indonesia:** Production and land-use emissions form part of exported products’ climate footprints.\n- **EU biofuel users:** Intended mitigation benefits depend on plantation history, peat status, management, and accounting boundaries. They cannot be inferred from biodiesel use alone. [T1:W8]\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Demand from India through pericoupling and from China, Pakistan, and the EU through telecoupling can strengthen domestic production incentives. Historical price–expansion associations and modeled increases in land rents show why higher profitability can increase land pressure, although destination-specific causal magnitudes remain unresolved. [T1:W5] [T1:W12]\n\n- **Spatial tradeoffs:** Importing systems obtain useful commodities, while Indonesian communities experience uneven combinations of employment, income, forest loss, water impacts, and land conflict. National income gains therefore cannot establish sustainability for every producing community or ecosystem. [T1:W4] [T1:W10] [T1:W20]\n\n- **Feedback loops:** Export levies finance domestic biodiesel support; stronger domestic demand can reduce export availability, potentially weakening the levy base supporting those subsidies. The supplied USDA report and fiscal study identify financing pressures, but their forecasts and dynamic associations should not be interpreted as a fully established causal cycle. [T1:W22] [T1:W23]\n\n- **Spillover effects:** International certification can influence clearing beyond certified supply areas through company relationships and local markets. A review reports spatially heterogeneous positive and negative effects in Kalimantan, with an insignificant net total effect at the assessed scale. Reduced clearing inside certified areas is therefore insufficient evidence of an equivalent reduction across the wider landscape. [T1:5]\n\n## 6. Research Gaps and Suggestions\n\n1. **Specify the period, spatial units, and sustainability objectives.** Which years and provinces are central? Is the priority poverty reduction, labor rights, biodiversity, climate, water, or a joint assessment? These choices determine appropriate boundaries, indicators, and counterfactuals.\n\n2. **Trace destination-specific supply chains and financial distribution.** Connect customs product codes and destinations to exporters, mills, plantations, and smallholders. Separate domestic consumption from exports and investigate who receives the resulting revenue. BPS provides an official production and trade baseline, but its catalog description is not an impact evaluation. [T1:W2]\n\n3. **Improve land-use and footprint attribution.** Distinguish total forest loss from oil-palm-associated loss, immediate conversion from delayed establishment, and emissions from new clearing from continuing peat emissions. Consumption-linked footprints allocating historical loss over time are not interchangeable with annual clearing figures. [T1:W6] [T1:W1]\n\n4. **Evaluate policies with counterfactual and distributional analysis.** Compare similar certified and uncertified producers, independent and contract smallholders, workers, and customary landholders. Combine household and worker evidence with spatial analysis; do not assume certification, yield improvement, or higher exports automatically delivers equitable conservation benefits. [T1:6] [T1:W12] [T1:W14]\n\n5. **Test spillovers and strengthen flow-based governance.** Verify Malaysian competitive responses, changes outside certified supply areas, and substitution toward other vegetable oils. Governance should connect importers, traders, mills, producers, and public authorities—for example, pairing traceability requirements with smallholder support, tenure safeguards, and enforceable forest and peat protections. IUCN cautions that indiscriminate substitution with lower-yielding oils can shift rather than eliminate biodiversity pressures. [T1:W7]\n\n## 7. Evidence Coverage\n\n**Strongest evidence:** Multiple sources support the connection between market-oriented palm oil production and Indonesian land-use pressures, while separate studies document welfare gains, climate consequences, and water impacts. These sources are complementary, not a single unified estimate of damage caused by exports. [T1:1] [T1:W4] [T1:W5] [T1:W8] [T1:W10]\n\n**Limited destination-specific evidence:** India’s trading role and the distant-market destinations are supported, but bilateral quantities, mill-level sourcing, payment distribution, and importer-specific environmental footprints are largely missing from the supplied material. Malaysia’s importance as a co-producer supports considering it, not asserting a demonstrated spillover effect. [T1:4] [T1:W1] [T1:W7]\n\n**Evidence limitations:** Several Rulli passages are summaries from the same paper, not independent corroboration; the first passage is also truncated. Historical certification findings should not be generalized automatically to later standards. Regulatory guidance establishes requirements, and the 2026 USDA report includes forecasts—not demonstrated environmental outcomes. [T1:1] [T1:4] [T1:7] [T1:W13] [T1:W22] [T1:W25]\n\n**Inferred without direct measurement:** Reverse commercial payment flows, possible reductions in importing-country land demand, and Malaysia’s response to procurement changes are analytical mechanisms rather than measured findings here. They are explicitly identified as unquantified or hypothetical and require transaction, spatial, and counterfactual evidence.",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
    "core_subnational_regions": "Jambi, Kalimantan Barat",
    "note": "LLM classification is consistent with the coupling database."
  },
  "map_data": {
    "focal_country": "IDN",
    "adm1_region": null,
    "mentioned_adm1_regions": [],
    "receiving_countries": [
      "IND",
      "CHN",
      "PAK"
    ],
    "spillover_countries": [
      "MYS"
    ],
    "flows": [
      {
        "category": "matter",
        "source": "IDN",
        "target": "IND",
        "direction": "Indonesia → India",
        "bidirectional": false
      },
      {
        "category": "matter",
        "source": "IDN",
        "target": "CHN",
        "direction": "Indonesia → China",
        "bidirectional": false
      },
      {
        "category": "matter",
        "source": "IDN",
        "target": "PAK",
        "direction": "Indonesia → Pakistan",
        "bidirectional": false
      },
      {
        "category": "matter",
        "source": "IDN",
        "target": null,
        "direction": "Indonesia → European Union",
        "bidirectional": false,
        "target_supranational": "European Union",
        "target_supranational_members": [
          "AUT",
          "BEL",
          "BGR",
          "HRV",
          "CYP",
          "CZE",
          "DNK",
          "EST",
          "FIN",
          "FRA",
          "DEU",
          "GRC",
          "HUN",
          "IRL",
          "ITA",
          "LVA",
          "LTU",
          "LUX",
          "MLT",
          "NLD",
          "POL",
          "PRT",
          "ROU",
          "SVK",
          "SVN",
          "ESP",
          "SWE"
        ]
      },
      {
        "category": "capital",
        "source": "IND",
        "target": "IDN",
        "direction": "India → Indonesia",
        "bidirectional": false
      },
      {
        "category": "capital",
        "source": "CHN",
        "target": "IDN",
        "direction": "China → Indonesia",
        "bidirectional": false
      },
      {
        "category": "capital",
        "source": "PAK",
        "target": "IDN",
        "direction": "Pakistan → Indonesia",
        "bidirectional": false
      },
      {
        "category": "capital",
        "source": null,
        "target": "IDN",
        "direction": "European Union → Indonesia",
        "bidirectional": false,
        "source_supranational": "European Union",
        "source_supranational_members": [
          "AUT",
          "BEL",
          "BGR",
          "HRV",
          "CYP",
          "CZE",
          "DNK",
          "EST",
          "FIN",
          "FRA",
          "DEU",
          "GRC",
          "HUN",
          "IRL",
          "ITA",
          "LVA",
          "LTU",
          "LUX",
          "MLT",
          "NLD",
          "POL",
          "PRT",
          "ROU",
          "SVK",
          "SVN",
          "ESP",
          "SWE"
        ]
      },
      {
        "category": "information",
        "source": "IDN",
        "target": null,
        "direction": "Bidirectional (Indonesia ↔ European Union)",
        "bidirectional": true,
        "target_supranational": "European Union",
        "target_supranational_members": [
          "AUT",
          "BEL",
          "BGR",
          "HRV",
          "CYP",
          "CZE",
          "DNK",
          "EST",
          "FIN",
          "FRA",
          "DEU",
          "GRC",
          "HUN",
          "IRL",
          "ITA",
          "LVA",
          "LTU",
          "LUX",
          "MLT",
          "NLD",
          "POL",
          "PRT",
          "ROU",
          "SVK",
          "SVN",
          "ESP",
          "SWE"
        ]
      }
    ]
  }
}
```
