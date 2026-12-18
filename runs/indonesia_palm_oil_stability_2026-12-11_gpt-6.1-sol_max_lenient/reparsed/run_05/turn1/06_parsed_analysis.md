# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "- **Intracoupling:** Plantation development, processing, domestic consumption, employment, and environmental change interact within Indonesia. These interactions are essential even when the research emphasizes exports.\n- **Pericoupling:** Indonesia exports palm oil to **India**, its leading export market in the supplied 2024 trade analysis. Counting shared maritime boundaries as adjacency, this is pericoupling at the national scale. The supplied Rulli summary places India under telecoupling; the classification here instead follows the explicit maritime-adjacency criterion. [T1:W2] [T1:4]\n- **Telecoupling:** Exports connect Indonesia with distant markets, including **China, Pakistan, and EU importing countries**. Historical consumption-footprint research also identifies the **United States and Japan**, although those footprints should not be interpreted as current direct bilateral imports. [T1:4] [T1:W2] [T1:W5]\n\nThe principal telecoupling category is **trade**, accompanied by capital and information flows. Geographic proximity alone does not establish additional pericoupling: specific Indonesia–Malaysia investment or Indonesia–Singapore pollution pathways require further evidence.",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia",
        "human_subsystem": "Independent and contract smallholders, plantation workers, estate companies, mills, refineries, exporters, domestic food and biodiesel industries, consumers, government agencies, and certification organizations.",
        "natural_subsystem": "Existing agricultural land, forests, peatlands, plantation ecosystems, wildlife habitat, soils, and watersheds.",
        "geographic_scope": "Indonesia nationally, with nested production landscapes in Sumatra, Kalimantan, and Papua. Evidence from individual sites should not automatically be generalized nationally."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Plantations → mills → refineries → Indonesian consumers, industrial users, or export ports.",
        "description": "Fresh fruit bunches are processed into palm oil and derivatives. The supplied Trase analysis estimates approximately **47 million tonnes of production in 2024**, with **53% consumed domestically**, demonstrating why domestic demand belongs in the analysis. [T1:W2]"
      },
      {
        "category": "capital",
        "direction": "Mills and processors → growers and workers; government → eligible smallholders; Indonesian firms → plantation and processing investment.",
        "description": "Crop payments, wages, reinvested revenue, and replanting support. These are the domestic uses of revenues that may originate from both adjacent and distant buyers. The supplied replanting assessment documents the subsidy programme but identifies financial and administrative participation barriers. [T1:W20]"
      },
      {
        "category": "energy",
        "direction": "Domestic biodiesel producers → Indonesian fuel users.",
        "description": "Energy contained in palm-derived biodiesel. Domestic biodiesel use connects agricultural production with energy policy; the study must distinguish implemented consumption from scenarios for higher blending levels. [T1:8] [T1:W23]"
      },
      {
        "category": "information",
        "direction": "Mills, certifiers, extension providers, and regulators → growers; growers and mills → monitoring institutions.",
        "description": "Production guidance, sustainability requirements, sourcing information, and compliance data. Research in 73 Sumatran villages found that commitment-specific training, incentives, and traceability often reached independent producers poorly. [T1:W19]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders and workers**",
        "description": "Make cultivation, land-acquisition, employment, and household livelihood decisions."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, mills, and refineries**",
        "description": "Organize sourcing, processing, investment, and access to markets."
      },
      {
        "level": "governments / policymakers",
        "name": "**National and subnational agencies**",
        "description": "Influence concessions, land rights, environmental enforcement, replanting, and domestic fuel demand."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, farmer organizations, researchers, and rights organizations**",
        "description": "Establish standards, support producers, monitor outcomes, and contest harmful practices."
      }
    ],
    "causes": {
      "economic": [
        "Expected crop returns, employment opportunities, domestic demand, and access to mills encourage production. National research associates palm oil prices with plantation expansion and forest loss, without establishing that every price change causes a particular clearing event. [T1:W4]"
      ],
      "political / institutional": [
        "Concession allocation, land tenure, enforcement, certification, and replanting eligibility influence where production occurs and who benefits. A West Kalimantan investigation illustrates how weak protection and enforcement can accompany land and livelihood losses. [T1:W21]"
      ],
      "technological / infrastructural": [
        "Processing capacity and plantation management enable production expansion. Historical evidence records rapid growth in Indonesian processing capacity; yield-gap research also identifies substantial—but conditional—potential to increase output on existing plantations. [T1:2] [T1:W12]"
      ],
      "ecological / biological": [
        "Plantation age, crop growth, and the condition of existing ecosystems influence productivity and the consequences of conversion. Yield improvement therefore depends on site conditions rather than a uniform national potential. [T1:W12]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Production can increase agricultural earnings and support poverty reduction. District research covering 2002–2015 finds gains largely through higher returns to agricultural labour; these historical findings do not establish universal benefits for every producer or community. [T1:W3]"
      ],
      "ecological / biological": [
        "**Indonesia:** Forest conversion and fragmentation can reduce habitat and biodiversity. National satellite research distinguishes direct forest-to-plantation conversion from plantations established after earlier clearing. [T1:W4]",
        "**Indonesian plantation landscapes:** Management can improve conditions on already cultivated land. A five-year Sumatran tree-island experiment improved biodiversity and ecosystem functioning without reducing total plantation-scale yield; it did not demonstrate replacement of natural forest functions. [T1:W14]"
      ],
      "cultural / social / demographic": [
        "**Indonesian communities and workers:** Benefits and burdens differ by livelihood history, land access, contractual status, and gender. Certification benefits varied between previously market-integrated and subsistence-dependent villages, while independent farmers were underrepresented in certified mill supply chains. [T1:W17] [T1:W18]",
        "**Affected communities:** Local investigations document land-rights and livelihood harms. Labour-risk evidence also warrants investigation, but does not establish abuse in every plantation or shipment. [T1:W21] [T1:W22]"
      ],
      "hydrological": [
        "**Indonesian watersheds:** Conversion can alter runoff and nutrient loading. In the Kais watershed, SWAT+ modelling estimated 21% greater surface runoff and increased nitrogen and phosphorus relative to its baseline; these are site-specific model results, not national measurements. [T1:W9]"
      ],
      "climatic / atmospheric": [
        "**Indonesia:** Forest conversion causes carbon-stock losses, and processing can generate methane emissions. Sumatran field research documents conversion-related carbon losses, while remote sensing has detected methane plumes from Indonesian mill effluent ponds. Neither study supplies a complete national sector inventory. [T1:W6] [T1:W10]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia — palm oil"
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia — sales payments",
        "human_subsystem": "Growers, workers, mills, refiners, exporters, and trade regulators.",
        "natural_subsystem": "Plantation–forest–peatland landscapes and associated soils, watersheds, and habitats.",
        "geographic_scope": "Indonesia; the locations supplying Indian buyers require additional tracing."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm oil"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — sales payments",
        "human_subsystem": "Importers, processors, manufacturers, consumers, and trade authorities.",
        "natural_subsystem": "Agricultural land, ecosystems, and water resources potentially affected by vegetable-oil substitution; actual domestic environmental changes are not established by the supplied evidence.",
        "geographic_scope": "India nationally, pending identification of importing ports, processors, and final users."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India.",
        "description": "Palm oil and potentially relevant derivatives; product composition and bilateral quantities need customs verification. India’s position as the leading 2024 export market is directly supported by the supplied trade analysis. [T1:W2] **Embodied resources:** Indonesian production-related water use and environmental footprints can be attributed to Indian demand. These are accounting relationships, not shipments of pollution or greenhouse gases. [T1:1] [T1:4]"
      },
      {
        "category": "capital",
        "direction": "Indian purchasers → Indonesian exporters and suppliers.",
        "description": "Reciprocal payments for commodity purchases. Their existence follows from commercial trade, but bilateral payment amounts and distribution among Indonesian actors are not provided."
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and workers; Indian consumers**",
        "description": "Participate in production and final demand."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian exporters and Indian importers, processors, and manufacturers**",
        "description": "Coordinate purchases, processing, and distribution."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian and Indian authorities**",
        "description": "Govern trade and production conditions; specific bilateral policy effects require investigation."
      }
    ],
    "causes": {
      "economic": [
        "Indian demand for palm-based products and Indonesia’s export supply connect the two economies. India also appears prominently in historical consumption-footprint research. [T1:W2] [T1:W5]"
      ],
      "cultural / social / demographic": [
        "Dietary and other consumption patterns contribute to demand in populous importing countries. Their relative importance within India should be measured rather than assumed. [T1:4]"
      ],
      "technological / infrastructural": [
        "Processing, storage, ports, and maritime logistics enable shipments. Indonesian processing expansion is documented, but the infrastructure and costs specific to India-bound routes remain unverified. [T1:2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia, sending oil:** Gains sales revenue and associated opportunities for growers, workers, and processors; the distribution of gains is unknown.",
        "**India, receiving oil:** Obtains industrial and consumer-product inputs. Effects on prices, affordability, and supply dependence require additional evidence."
      ],
      "ecological / biological": [
        "**Indonesia, sending oil:** A share of production-related forest and habitat pressures may be attributed to Indian consumption through supply-chain accounting. The supplied evidence does not identify the additional forest loss caused by Indian demand alone. [T1:1] [T1:4]"
      ],
      "hydrological": [
        "**Indonesia, sending oil:** Production-related water use and fertilizer pollution can enter the footprint associated with exports.",
        "**India, receiving oil:** A consumption footprint does not demonstrate changes in Indian rivers or groundwater. Moreover, a **grey water footprint is a calculated dilution requirement**, not a measured volume of wastewater exported. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia, production system:** Conversion-related emissions arise where land-use change occurs.",
        "**India, consumption system:** Some emissions may be assigned to its demand for accounting purposes; this must not be counted as an additional physical emission. [T1:4]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — palm oil and sourcing information"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and market requirements",
        "human_subsystem": "Growers, workers, plantation groups, mills, exporters, regulators, and certification participants.",
        "natural_subsystem": "Plantation mosaics, forests, peatlands, soils, watersheds, and wildlife habitat.",
        "geographic_scope": "Indonesia and the production catchments supplying distant buyers."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm oil"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — purchase payments",
        "human_subsystem": "Importers, processors, manufacturers, and consumers.",
        "natural_subsystem": "Domestic agricultural land and water systems; environmental consequences of import substitution are not measured here.",
        "geographic_scope": "China. Historical evidence identifies processed Indonesian palm oil imports, and the supplied 2024 analysis identifies China as a major destination. [T1:2] [T1:W2]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm oil"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — purchase payments",
        "human_subsystem": "Importers, processors, manufacturers, and consumers.",
        "natural_subsystem": "Agricultural land and water resources; domestic ecological effects remain unmeasured.",
        "geographic_scope": "Pakistan, identified as the second-largest 2024 export market in the supplied analysis. [T1:W2]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "EU importing countries — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "EU institutions and importing countries — payments and regulatory information",
        "human_subsystem": "Importers, food and biofuel industries, consumers, regulators, and policymakers.",
        "natural_subsystem": "European agricultural ecosystems and resources potentially affected by substitution; effects are not quantified in the supplied material.",
        "geographic_scope": "Relevant EU member states, aggregated provisionally. Trade, consumption, and policy links are documented, but current member-state volumes require verification. [T1:4] [T1:W5] [T1:W24]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States — historical final consumption"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States — historical bioenergy policy signals",
        "human_subsystem": "Consumers, manufacturers, and bioenergy policymakers.",
        "natural_subsystem": "Domestic agroecosystems and associated resources; local environmental responses are not established.",
        "geographic_scope": "United States. Historical footprints and policy connections do not establish current direct shipment volumes. [T1:4] [T1:W5]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Japan — historical final consumption",
        "human_subsystem": "Consumers and industries using palm-containing goods.",
        "natural_subsystem": "Domestic agricultural ecosystems and resources; effects are not evaluated in the supplied evidence.",
        "geographic_scope": "Japan, represented as a historical consumption-footprint destination, potentially through intermediate countries. [T1:W5]"
      },
      {
        "role": "spillover",
        "system_scope": "candidate, not confirmed",
        "name": "Malaysia",
        "human_subsystem": "Malaysian growers, workers, processors, and exporters potentially affected if buyers switch suppliers.",
        "natural_subsystem": "Malaysian plantation landscapes and remaining forest and peat habitats potentially affected by changes in production incentives.",
        "geographic_scope": "Malaysia, including Peninsular Malaysia, Sabah, and Sarawak; responsive production locations have not been identified.",
        "evidence_status": "Malaysia is an established major producer, but buyer switching and resulting land-use changes are **hypotheses**, not demonstrated outcomes here. [T1:W11]",
        "malaysia’s_adjacency_does_not_prevent_it_from_being_a_spillover_system_of_an_indonesia–eu_interaction": "**system role and the distance between the primary trading systems are different classifications**."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → intermediate processors and trading systems → US and Japanese final consumption.",
        "description": "Palm oil and derivatives. Available sources support these trade connections, but they do not provide a consistent, current bilateral product-and-volume matrix. [T1:4] [T1:W2] Historically modelled supply-chain connections, not verified current direct shipments. [T1:W5] **Embodied resources:** Virtual water and associated land-use and emissions footprints can be allocated to demand. Land, pollution, and production emissions are not physically transported inside the commodity as those accounting footprints. [T1:1] [T1:4]"
      },
      {
        "category": "capital",
        "direction": "Distant purchasers → Indonesian exporters → domestic suppliers and workers.",
        "description": "Commodity payments; the international leg belongs here, while subsequent domestic distribution belongs under intracoupling. Values and distribution remain unquantified."
      },
      {
        "category": "information",
        "direction": "Foreign policymakers, buyers, and certification bodies → Indonesian supply-chain actors.",
        "description": "Historical bioenergy incentives, purchasing conditions, sustainability standards, and traceability requirements. EU requirements for plot-level information are documented; regulatory requirements are not evidence of universal compliance. [T1:4] [T1:W24]"
      },
      {
        "category": "information",
        "direction": "International buyer sourcing decisions and market signals → Malaysian producers.",
        "description": "A proposed spillover pathway if purchases shift between suppliers; not empirically demonstrated by the supplied sources."
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and workers; distant consumers**",
        "description": "Shape production decisions, livelihoods, and final demand."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Export groups and overseas buyers**",
        "description": "Coordinate flows and sourcing. Four groups—Royal Golden Eagle, Sinar Mas, Musim Mas, and Wilmar—accounted for 52% of 2024 export volume in the supplied Trase analysis. [T1:W2]"
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian, EU, US, and importing-country authorities**",
        "description": "Influence production, market access, bioenergy demand, and due diligence."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO and other monitoring, research, and rights organizations**",
        "description": "Establish standards and evaluate environmental and social outcomes."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Malaysian producers and exporters**",
        "description": "Candidate agents responding to buyer switching; that response remains unverified."
      }
    ],
    "causes": {
      "economic": [
        "Food, industrial, and historical biofuel demand connects distant consumption with Indonesian production. Final-demand analysis shows that indirect product chains can conceal demand not visible in bilateral palm oil statistics. [T1:4] [T1:W5]"
      ],
      "political / institutional": [
        "Foreign bioenergy policies historically encouraged demand, while sustainability regulation can constrain sourcing and require traceability. These are different policy mechanisms and should not be treated as uniformly increasing or decreasing demand. [T1:4] [T1:W24]"
      ],
      "technological / infrastructural": [
        "Processing capacity, international logistics, and traceability systems enable or condition participation in distant markets. Historical processing expansion is documented, while recent evidence identifies continuing traceability gaps. [T1:2] [T1:W19]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia, sending oil:** Export sales support revenue and employment, but their benefits differ among companies, contract growers, independent growers, and workers.",
        "**Receiving markets:** Obtain commodity inputs; compliance can introduce additional tasks and costs, whose magnitude is not quantified here.",
        "**Malaysia, candidate spillover:** Buyer switching could change revenues and production incentives; direction and magnitude remain hypothetical."
      ],
      "ecological / biological": [
        "**Indonesia, sending oil:** Export-associated production can contribute to deforestation and fragmentation, depending on sourcing and previous land cover. National impacts cannot all be attributed to distant consumers. [T1:1] [T1:W4]",
        "**Malaysia, candidate spillover:** Additional demand could alter production pressure, but neither expansion nor avoided conversion is demonstrated."
      ],
      "climatic / atmospheric": [
        "**Indonesia, production system:** Conversion-related carbon losses and processing emissions contribute to the climate footprint of supplied products. [T1:W6] [T1:W10]",
        "**Receiving systems:** Consumption-based accounting can assign responsibility for some of these emissions, without implying an additional release at the importing border. [T1:4]"
      ],
      "cultural / social / demographic": [
        "**Indonesian producers and workers:** Market participation does not guarantee equitable benefits. Independent farmers’ limited participation in certified sourcing and documented labour risks require separate assessment from aggregate export earnings. [T1:W18] [T1:W22]"
      ],
      "political / institutional": [
        "**Indonesia and the EU:** Sustainability measures have generated formal trade disputes. WTO findings distinguish legitimate environmental objectives from discriminatory administration and procedural shortcomings; they do not establish that environmental trade requirements are inherently unlawful. [T1:W25]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Demand from India and distant markets can strengthen investment, processing, and cultivation within Indonesia. The national association between prices, plantation expansion, and forest loss supports examining this connection, but does not identify the marginal effect of each importing country. [T1:1] [T1:W4]",
    "**Offset:** Increasing domestic consumption can offset reduced demand from particular export markets, sustaining production pressures. The supplied analysis estimates 53% domestic consumption in 2024, while higher-biodiesel scenarios illustrate potential competition between domestic fuel use and exports—not observed outcomes of every proposed mandate. [T1:W2] [T1:W23]",
    "**Spatial tradeoffs:** Importing systems obtain products while Indonesian production landscapes bear much of the associated habitat, water, and carbon burden. Within Indonesia, agricultural earnings can coexist with land-rights losses and environmental costs, so national revenue is not an adequate measure of sustainability or distributional fairness. [T1:4] [T1:W3] [T1:W21]",
    "**Spillover effects:** International certification can affect land use beyond certified supply bases. A review of Kalimantan research reports heterogeneous positive and negative spillover effects, with an insignificant combined net effect in that analysis. Under the national boundary used here, these effects occur within Indonesia; neighbouring concessions are not automatically separate national-scale pericouplings. [T1:5]"
  ],
  "research_gaps": [
    "**Define the study period and sustainability objectives.** Which years, provinces, and products are included? Distinguish crude oil, refined oil, derivatives, food uses, and biodiesel, and select explicit economic, ecological, social, water, and climate indicators.",
    "**Trace production to buyers and final consumers.** Link plantations and smallholder plots to mills, corporate groups, customs records, and downstream products. Combine physical tracing with final-demand analysis, keeping direct imports separate from indirect consumption. Unidentified export flows and historical sourcing gaps are consequential limitations. [T1:W2] [T1:W5]",
    "**Separate footprint allocation from causal attribution.** Estimate how exports, domestic demand, prices, policy, and land governance independently influence expansion. A buyer’s allocated historical deforestation footprint is not the same as forest loss that would have been avoided without that buyer.",
    "**Disaggregate benefits and harms.** Compare independent and contract smallholders, workers, women, customary landholders, and previously subsistence-dependent communities. Measure net household benefits, land access, labour conditions, and exposure to environmental damage—not merely output or export value.",
    "**Verify spillover pathways rather than assuming them.** Investigate Malaysian supplier substitution, cross-border investment, and transboundary haze separately. The supplied 2015 fire assessment neither isolates palm oil’s contribution nor quantifies overseas losses. [T1:W8]",
    "**Evaluate flow-based governance.** Following Liu (2023), connect importing-market due diligence with Indonesian land enforcement, inclusive sourcing, farmer support, and landscape monitoring. Test outcomes beyond certified suppliers and check whether greater profitability encourages additional land acquisition; Jambi evidence shows that productivity improvements do not automatically save land. [T1:5] [T1:W13]"
  ],
  "evidence_coverage_note": "**Strongest support:** Indonesian land-use and carbon pressures are supported by several complementary sources, including spatial analysis, field measurements, and the supplied Rulli synthesis. These sources cover different periods and methods rather than forming one interchangeable national estimate. Heterogeneous livelihood and certification outcomes also have multiple empirical sources. [T1:1] [T1:W4] [T1:W6] [T1:W17] [T1:W18]\n\n**Limited support:** The recent destination rankings and 2024 domestic-consumption estimate rely principally on the supplied Trase analysis. US and Japanese connections are well-supported as historical consumption footprints, not current direct trade statistics. The generic regional passage does not establish specific Indonesia–Malaysia investment or pollution flows. [T1:W2] [T1:W5] [T1:7]\n\n**Inferred without direct measurement:** Reciprocal sales payments are structurally expected but unquantified; environmental changes inside importing countries and Malaysian responses to buyer switching remain unverified. The analysis uses the supplied passages and web summaries, not independent full-text verification. It therefore identifies a defensible research structure, but cannot yet quantify the causal sustainability impact of Indonesian exports by destination.",
  "raw_text": "**Scope:** I treat Indonesia as the focal coupled human and natural system (CHANS), following Liu’s (2017) metacoupling framework. Because the research description does not specify years or sustainability indicators, this is a **national-scale scoping analysis**, not an estimate of impacts caused specifically by exports. Which years, provinces, and outcomes—livelihoods, biodiversity, water, climate, or governance—are your priorities?\n\nA central distinction is that **production impacts are not identical to export-driven impacts**. Domestic consumption, previous land cover, plantation management, and land governance also shape sustainability outcomes.\n\n## 1. Coupling Classification\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, employment, and environmental change interact within Indonesia. These interactions are essential even when the research emphasizes exports.\n- **Pericoupling:** Indonesia exports palm oil to **India**, its leading export market in the supplied 2024 trade analysis. Counting shared maritime boundaries as adjacency, this is pericoupling at the national scale. The supplied Rulli summary places India under telecoupling; the classification here instead follows the explicit maritime-adjacency criterion. [T1:W2] [T1:4]\n- **Telecoupling:** Exports connect Indonesia with distant markets, including **China, Pakistan, and EU importing countries**. Historical consumption-footprint research also identifies the **United States and Japan**, although those footprints should not be interpreted as current direct bilateral imports. [T1:4] [T1:W2] [T1:W5]\n\nThe principal telecoupling category is **trade**, accompanied by capital and information flows. Geographic proximity alone does not establish additional pericoupling: specific Indonesia–Malaysia investment or Indonesia–Singapore pollution pathways require further evidence.\n\n## 2. Intracoupling Analysis — within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia**\n- **Human subsystem:** Independent and contract smallholders, plantation workers, estate companies, mills, refineries, exporters, domestic food and biodiesel industries, consumers, government agencies, and certification organizations.\n- **Natural subsystem:** Existing agricultural land, forests, peatlands, plantation ecosystems, wildlife habitat, soils, and watersheds.\n- **Geographic scope:** Indonesia nationally, with nested production landscapes in Sumatra, Kalimantan, and Papua. Evidence from individual sites should not automatically be generalized nationally.\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Plantations → mills → refineries → Indonesian consumers, industrial users, or export ports.\n- **Description:** Fresh fruit bunches are processed into palm oil and derivatives. The supplied Trase analysis estimates approximately **47 million tonnes of production in 2024**, with **53% consumed domestically**, demonstrating why domestic demand belongs in the analysis. [T1:W2]\n\n**Capital Flow**\n- **Direction:** Mills and processors → growers and workers; government → eligible smallholders; Indonesian firms → plantation and processing investment.\n- **Description:** Crop payments, wages, reinvested revenue, and replanting support. These are the domestic uses of revenues that may originate from both adjacent and distant buyers. The supplied replanting assessment documents the subsidy programme but identifies financial and administrative participation barriers. [T1:W20]\n\n**Energy Flow**\n- **Direction:** Domestic biodiesel producers → Indonesian fuel users.\n- **Description:** Energy contained in palm-derived biodiesel. Domestic biodiesel use connects agricultural production with energy policy; the study must distinguish implemented consumption from scenarios for higher blending levels. [T1:8] [T1:W23]\n\n**Information Flow**\n- **Direction:** Mills, certifiers, extension providers, and regulators → growers; growers and mills → monitoring institutions.\n- **Description:** Production guidance, sustainability requirements, sourcing information, and compliance data. Research in 73 Sumatran villages found that commitment-specific training, incentives, and traceability often reached independent producers poorly. [T1:W19]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders and workers:** Make cultivation, land-acquisition, employment, and household livelihood decisions.\n- [Firms / traders / corporations] **Plantation companies, mills, and refineries:** Organize sourcing, processing, investment, and access to markets.\n- [Governments / policymakers] **National and subnational agencies:** Influence concessions, land rights, environmental enforcement, replanting, and domestic fuel demand.\n- [Organizations / NGOs] **RSPO, farmer organizations, researchers, and rights organizations:** Establish standards, support producers, monitor outcomes, and contest harmful practices.\n\nOil palm crops and affected wildlife should not automatically be labelled agents: their active role in mediating a particular interaction would need to be specified.\n\n### 2.4 Causes\n\n**Economic**\n- Expected crop returns, employment opportunities, domestic demand, and access to mills encourage production. National research associates palm oil prices with plantation expansion and forest loss, without establishing that every price change causes a particular clearing event. [T1:W4]\n\n**Political / Institutional**\n- Concession allocation, land tenure, enforcement, certification, and replanting eligibility influence where production occurs and who benefits. A West Kalimantan investigation illustrates how weak protection and enforcement can accompany land and livelihood losses. [T1:W21]\n\n**Technological / Infrastructural**\n- Processing capacity and plantation management enable production expansion. Historical evidence records rapid growth in Indonesian processing capacity; yield-gap research also identifies substantial—but conditional—potential to increase output on existing plantations. [T1:2] [T1:W12]\n\n**Ecological / Biological**\n- Plantation age, crop growth, and the condition of existing ecosystems influence productivity and the consequences of conversion. Yield improvement therefore depends on site conditions rather than a uniform national potential. [T1:W12]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia:** Production can increase agricultural earnings and support poverty reduction. District research covering 2002–2015 finds gains largely through higher returns to agricultural labour; these historical findings do not establish universal benefits for every producer or community. [T1:W3]\n\n**Ecological / Biological**\n- **Indonesia:** Forest conversion and fragmentation can reduce habitat and biodiversity. National satellite research distinguishes direct forest-to-plantation conversion from plantations established after earlier clearing. [T1:W4]\n- **Indonesian plantation landscapes:** Management can improve conditions on already cultivated land. A five-year Sumatran tree-island experiment improved biodiversity and ecosystem functioning without reducing total plantation-scale yield; it did not demonstrate replacement of natural forest functions. [T1:W14]\n\n**Cultural / Social / Demographic**\n- **Indonesian communities and workers:** Benefits and burdens differ by livelihood history, land access, contractual status, and gender. Certification benefits varied between previously market-integrated and subsistence-dependent villages, while independent farmers were underrepresented in certified mill supply chains. [T1:W17] [T1:W18]\n- **Affected communities:** Local investigations document land-rights and livelihood harms. Labour-risk evidence also warrants investigation, but does not establish abuse in every plantation or shipment. [T1:W21] [T1:W22]\n\n**Hydrological**\n- **Indonesian watersheds:** Conversion can alter runoff and nutrient loading. In the Kais watershed, SWAT+ modelling estimated 21% greater surface runoff and increased nitrogen and phosphorus relative to its baseline; these are site-specific model results, not national measurements. [T1:W9]\n\n**Climatic / Atmospheric**\n- **Indonesia:** Forest conversion causes carbon-stock losses, and processing can generate methane emissions. Sumatran field research documents conversion-related carbon losses, while remote sensing has detected methane plumes from Indonesian mill effluent ponds. Neither study supplies a complete national sector inventory. [T1:W6] [T1:W10]\n\n## 3. Pericoupling Analysis — Indonesia–India\n\n### 3.1 Systems Identification\n\nThe paired headings below describe different roles of the same system.\n\n**Sending System (adjacent): Indonesia — palm oil**\n**Receiving System (adjacent): Indonesia — sales payments**\n- **Human subsystem:** Growers, workers, mills, refiners, exporters, and trade regulators.\n- **Natural subsystem:** Plantation–forest–peatland landscapes and associated soils, watersheds, and habitats.\n- **Geographic scope:** Indonesia; the locations supplying Indian buyers require additional tracing.\n\n**Receiving System (adjacent): India — palm oil**\n**Sending System (adjacent): India — sales payments**\n- **Human subsystem:** Importers, processors, manufacturers, consumers, and trade authorities.\n- **Natural subsystem:** Agricultural land, ecosystems, and water resources potentially affected by vegetable-oil substitution; actual domestic environmental changes are not established by the supplied evidence.\n- **Geographic scope:** India nationally, pending identification of importing ports, processors, and final users.\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India.\n- **Description:** Palm oil and potentially relevant derivatives; product composition and bilateral quantities need customs verification. India’s position as the leading 2024 export market is directly supported by the supplied trade analysis. [T1:W2]\n- **Embodied resources:** Indonesian production-related water use and environmental footprints can be attributed to Indian demand. These are accounting relationships, not shipments of pollution or greenhouse gases. [T1:1] [T1:4]\n\n**Capital Flow**\n- **Direction:** Indian purchasers → Indonesian exporters and suppliers.\n- **Description:** Reciprocal payments for commodity purchases. Their existence follows from commercial trade, but bilateral payment amounts and distribution among Indonesian actors are not provided.\n\n### 3.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers; Indian consumers:** Participate in production and final demand.\n- [Firms / traders / corporations] **Indonesian exporters and Indian importers, processors, and manufacturers:** Coordinate purchases, processing, and distribution.\n- [Governments / policymakers] **Indonesian and Indian authorities:** Govern trade and production conditions; specific bilateral policy effects require investigation.\n\n### 3.4 Causes\n\n**Economic**\n- Indian demand for palm-based products and Indonesia’s export supply connect the two economies. India also appears prominently in historical consumption-footprint research. [T1:W2] [T1:W5]\n\n**Cultural / Social / Demographic**\n- Dietary and other consumption patterns contribute to demand in populous importing countries. Their relative importance within India should be measured rather than assumed. [T1:4]\n\n**Technological / Infrastructural**\n- Processing, storage, ports, and maritime logistics enable shipments. Indonesian processing expansion is documented, but the infrastructure and costs specific to India-bound routes remain unverified. [T1:2]\n\n### 3.5 Effects\n\nThese are effects associated with the production–trade connection, **not quantified causal impacts attributable specifically to Indian purchases**.\n\n**Economic**\n- **Indonesia, sending oil:** Gains sales revenue and associated opportunities for growers, workers, and processors; the distribution of gains is unknown.\n- **India, receiving oil:** Obtains industrial and consumer-product inputs. Effects on prices, affordability, and supply dependence require additional evidence.\n\n**Ecological / Biological**\n- **Indonesia, sending oil:** A share of production-related forest and habitat pressures may be attributed to Indian consumption through supply-chain accounting. The supplied evidence does not identify the additional forest loss caused by Indian demand alone. [T1:1] [T1:4]\n\n**Hydrological**\n- **Indonesia, sending oil:** Production-related water use and fertilizer pollution can enter the footprint associated with exports.\n- **India, receiving oil:** A consumption footprint does not demonstrate changes in Indian rivers or groundwater. Moreover, a **grey water footprint is a calculated dilution requirement**, not a measured volume of wastewater exported. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia, production system:** Conversion-related emissions arise where land-use change occurs.\n- **India, consumption system:** Some emissions may be assigned to its demand for accounting purposes; this must not be counted as an additional physical emission. [T1:4]\n\n## 4. Telecoupling Analysis — distant markets\n\n### 4.1 Systems Identification\n\n**Sending System (distant): Indonesia — palm oil and sourcing information**\n**Receiving System (distant): Indonesia — payments and market requirements**\n- **Human subsystem:** Growers, workers, plantation groups, mills, exporters, regulators, and certification participants.\n- **Natural subsystem:** Plantation mosaics, forests, peatlands, soils, watersheds, and wildlife habitat.\n- **Geographic scope:** Indonesia and the production catchments supplying distant buyers.\n\n**Receiving System (distant): China — palm oil**\n**Sending System (distant): China — purchase payments**\n- **Human subsystem:** Importers, processors, manufacturers, and consumers.\n- **Natural subsystem:** Domestic agricultural land and water systems; environmental consequences of import substitution are not measured here.\n- **Geographic scope:** China. Historical evidence identifies processed Indonesian palm oil imports, and the supplied 2024 analysis identifies China as a major destination. [T1:2] [T1:W2]\n\n**Receiving System (distant): Pakistan — palm oil**\n**Sending System (distant): Pakistan — purchase payments**\n- **Human subsystem:** Importers, processors, manufacturers, and consumers.\n- **Natural subsystem:** Agricultural land and water resources; domestic ecological effects remain unmeasured.\n- **Geographic scope:** Pakistan, identified as the second-largest 2024 export market in the supplied analysis. [T1:W2]\n\n**Receiving System (distant): EU importing countries — palm products**\n**Sending System (distant): EU institutions and importing countries — payments and regulatory information**\n- **Human subsystem:** Importers, food and biofuel industries, consumers, regulators, and policymakers.\n- **Natural subsystem:** European agricultural ecosystems and resources potentially affected by substitution; effects are not quantified in the supplied material.\n- **Geographic scope:** Relevant EU member states, aggregated provisionally. Trade, consumption, and policy links are documented, but current member-state volumes require verification. [T1:4] [T1:W5] [T1:W24]\n\n**Receiving System (distant): United States — historical final consumption**\n**Sending System (distant): United States — historical bioenergy policy signals**\n- **Human subsystem:** Consumers, manufacturers, and bioenergy policymakers.\n- **Natural subsystem:** Domestic agroecosystems and associated resources; local environmental responses are not established.\n- **Geographic scope:** United States. Historical footprints and policy connections do not establish current direct shipment volumes. [T1:4] [T1:W5]\n\n**Receiving System (distant): Japan — historical final consumption**\n- **Human subsystem:** Consumers and industries using palm-containing goods.\n- **Natural subsystem:** Domestic agricultural ecosystems and resources; effects are not evaluated in the supplied evidence.\n- **Geographic scope:** Japan, represented as a historical consumption-footprint destination, potentially through intermediate countries. [T1:W5]\n\n**Spillover System — candidate, not confirmed: Malaysia**\n- **Human subsystem:** Malaysian growers, workers, processors, and exporters potentially affected if buyers switch suppliers.\n- **Natural subsystem:** Malaysian plantation landscapes and remaining forest and peat habitats potentially affected by changes in production incentives.\n- **Geographic scope:** Malaysia, including Peninsular Malaysia, Sabah, and Sarawak; responsive production locations have not been identified.\n- **Evidence status:** Malaysia is an established major producer, but buyer switching and resulting land-use changes are **hypotheses**, not demonstrated outcomes here. [T1:W11]\n\nMalaysia’s adjacency does not prevent it from being a spillover system of an Indonesia–EU interaction: **system role and the distance between the primary trading systems are different classifications**.\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, and EU importing countries.\n- **Description:** Palm oil and derivatives. Available sources support these trade connections, but they do not provide a consistent, current bilateral product-and-volume matrix. [T1:4] [T1:W2]\n- **Direction:** Indonesia → intermediate processors and trading systems → US and Japanese final consumption.\n- **Description:** Historically modelled supply-chain connections, not verified current direct shipments. [T1:W5]\n- **Embodied resources:** Virtual water and associated land-use and emissions footprints can be allocated to demand. Land, pollution, and production emissions are not physically transported inside the commodity as those accounting footprints. [T1:1] [T1:4]\n\n**Capital Flow**\n- **Direction:** Distant purchasers → Indonesian exporters → domestic suppliers and workers.\n- **Description:** Commodity payments; the international leg belongs here, while subsequent domestic distribution belongs under intracoupling. Values and distribution remain unquantified.\n\n**Information Flow**\n- **Direction:** Foreign policymakers, buyers, and certification bodies → Indonesian supply-chain actors.\n- **Description:** Historical bioenergy incentives, purchasing conditions, sustainability standards, and traceability requirements. EU requirements for plot-level information are documented; regulatory requirements are not evidence of universal compliance. [T1:4] [T1:W24]\n\n**Information Flow**\n- **Direction:** International buyer sourcing decisions and market signals → Malaysian producers.\n- **Description:** A proposed spillover pathway if purchases shift between suppliers; not empirically demonstrated by the supplied sources.\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers; distant consumers:** Shape production decisions, livelihoods, and final demand.\n- [Firms / traders / corporations] **Export groups and overseas buyers:** Coordinate flows and sourcing. Four groups—Royal Golden Eagle, Sinar Mas, Musim Mas, and Wilmar—accounted for 52% of 2024 export volume in the supplied Trase analysis. [T1:W2]\n- [Governments / policymakers] **Indonesian, EU, US, and importing-country authorities:** Influence production, market access, bioenergy demand, and due diligence.\n- [Organizations / NGOs] **RSPO and other monitoring, research, and rights organizations:** Establish standards and evaluate environmental and social outcomes.\n- [Firms / traders / corporations] **Malaysian producers and exporters:** Candidate agents responding to buyer switching; that response remains unverified.\n\n### 4.4 Causes\n\n**Economic**\n- Food, industrial, and historical biofuel demand connects distant consumption with Indonesian production. Final-demand analysis shows that indirect product chains can conceal demand not visible in bilateral palm oil statistics. [T1:4] [T1:W5]\n\n**Political / Institutional**\n- Foreign bioenergy policies historically encouraged demand, while sustainability regulation can constrain sourcing and require traceability. These are different policy mechanisms and should not be treated as uniformly increasing or decreasing demand. [T1:4] [T1:W24]\n\n**Technological / Infrastructural**\n- Processing capacity, international logistics, and traceability systems enable or condition participation in distant markets. Historical processing expansion is documented, while recent evidence identifies continuing traceability gaps. [T1:2] [T1:W19]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia, sending oil:** Export sales support revenue and employment, but their benefits differ among companies, contract growers, independent growers, and workers.\n- **Receiving markets:** Obtain commodity inputs; compliance can introduce additional tasks and costs, whose magnitude is not quantified here.\n- **Malaysia, candidate spillover:** Buyer switching could change revenues and production incentives; direction and magnitude remain hypothetical.\n\n**Ecological / Biological**\n- **Indonesia, sending oil:** Export-associated production can contribute to deforestation and fragmentation, depending on sourcing and previous land cover. National impacts cannot all be attributed to distant consumers. [T1:1] [T1:W4]\n- **Malaysia, candidate spillover:** Additional demand could alter production pressure, but neither expansion nor avoided conversion is demonstrated.\n\n**Climatic / Atmospheric**\n- **Indonesia, production system:** Conversion-related carbon losses and processing emissions contribute to the climate footprint of supplied products. [T1:W6] [T1:W10]\n- **Receiving systems:** Consumption-based accounting can assign responsibility for some of these emissions, without implying an additional release at the importing border. [T1:4]\n\n**Cultural / Social / Demographic**\n- **Indonesian producers and workers:** Market participation does not guarantee equitable benefits. Independent farmers’ limited participation in certified sourcing and documented labour risks require separate assessment from aggregate export earnings. [T1:W18] [T1:W22]\n\n**Political / Institutional**\n- **Indonesia and the EU:** Sustainability measures have generated formal trade disputes. WTO findings distinguish legitimate environmental objectives from discriminatory administration and procedural shortcomings; they do not establish that environmental trade requirements are inherently unlawful. [T1:W25]\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Demand from India and distant markets can strengthen investment, processing, and cultivation within Indonesia. The national association between prices, plantation expansion, and forest loss supports examining this connection, but does not identify the marginal effect of each importing country. [T1:1] [T1:W4]\n\n- **Offset:** Increasing domestic consumption can offset reduced demand from particular export markets, sustaining production pressures. The supplied analysis estimates 53% domestic consumption in 2024, while higher-biodiesel scenarios illustrate potential competition between domestic fuel use and exports—not observed outcomes of every proposed mandate. [T1:W2] [T1:W23]\n\n- **Spatial tradeoffs:** Importing systems obtain products while Indonesian production landscapes bear much of the associated habitat, water, and carbon burden. Within Indonesia, agricultural earnings can coexist with land-rights losses and environmental costs, so national revenue is not an adequate measure of sustainability or distributional fairness. [T1:4] [T1:W3] [T1:W21]\n\n- **Spillover effects:** International certification can affect land use beyond certified supply bases. A review of Kalimantan research reports heterogeneous positive and negative spillover effects, with an insignificant combined net effect in that analysis. Under the national boundary used here, these effects occur within Indonesia; neighbouring concessions are not automatically separate national-scale pericouplings. [T1:5]\n\n## 6. Research Gaps and Suggestions\n\n1. **Define the study period and sustainability objectives.** Which years, provinces, and products are included? Distinguish crude oil, refined oil, derivatives, food uses, and biodiesel, and select explicit economic, ecological, social, water, and climate indicators.\n\n2. **Trace production to buyers and final consumers.** Link plantations and smallholder plots to mills, corporate groups, customs records, and downstream products. Combine physical tracing with final-demand analysis, keeping direct imports separate from indirect consumption. Unidentified export flows and historical sourcing gaps are consequential limitations. [T1:W2] [T1:W5]\n\n3. **Separate footprint allocation from causal attribution.** Estimate how exports, domestic demand, prices, policy, and land governance independently influence expansion. A buyer’s allocated historical deforestation footprint is not the same as forest loss that would have been avoided without that buyer.\n\n4. **Disaggregate benefits and harms.** Compare independent and contract smallholders, workers, women, customary landholders, and previously subsistence-dependent communities. Measure net household benefits, land access, labour conditions, and exposure to environmental damage—not merely output or export value.\n\n5. **Verify spillover pathways rather than assuming them.** Investigate Malaysian supplier substitution, cross-border investment, and transboundary haze separately. The supplied 2015 fire assessment neither isolates palm oil’s contribution nor quantifies overseas losses. [T1:W8]\n\n6. **Evaluate flow-based governance.** Following Liu (2023), connect importing-market due diligence with Indonesian land enforcement, inclusive sourcing, farmer support, and landscape monitoring. Test outcomes beyond certified suppliers and check whether greater profitability encourages additional land acquisition; Jambi evidence shows that productivity improvements do not automatically save land. [T1:5] [T1:W13]\n\n## 7. Evidence Coverage\n\n**Strongest support:** Indonesian land-use and carbon pressures are supported by several complementary sources, including spatial analysis, field measurements, and the supplied Rulli synthesis. These sources cover different periods and methods rather than forming one interchangeable national estimate. Heterogeneous livelihood and certification outcomes also have multiple empirical sources. [T1:1] [T1:W4] [T1:W6] [T1:W17] [T1:W18]\n\n**Limited support:** The recent destination rankings and 2024 domestic-consumption estimate rely principally on the supplied Trase analysis. US and Japanese connections are well-supported as historical consumption footprints, not current direct trade statistics. The generic regional passage does not establish specific Indonesia–Malaysia investment or pollution flows. [T1:W2] [T1:W5] [T1:7]\n\n**Inferred without direct measurement:** Reciprocal sales payments are structurally expected but unquantified; environmental changes inside importing countries and Malaysian responses to buyer switching remain unverified. The analysis uses the supplied passages and web summaries, not independent full-text verification. It therefore identifies a defensible research structure, but cannot yet quantify the causal sustainability impact of Indonesian exports by destination.",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ Japan (JPN): TELECOUPLED",
    "core_subnational_regions": "Kalimantan Barat",
    "note": "LLM classification is consistent with the coupling database."
  },
  "map_data": {
    "focal_country": "IDN",
    "adm1_region": null,
    "mentioned_adm1_regions": [],
    "receiving_countries": [
      "IND",
      "CHN",
      "PAK",
      "USA",
      "JPN"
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
        "category": "matter",
        "source": "IDN",
        "target": "USA",
        "direction": "Indonesia → United States",
        "bidirectional": false
      },
      {
        "category": "matter",
        "source": "IDN",
        "target": "JPN",
        "direction": "Indonesia → Japan",
        "bidirectional": false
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
        "category": "capital",
        "source": "USA",
        "target": "IDN",
        "direction": "United States → Indonesia",
        "bidirectional": false
      },
      {
        "category": "capital",
        "source": "JPN",
        "target": "IDN",
        "direction": "Japan → Indonesia",
        "bidirectional": false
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
      },
      {
        "category": "information",
        "source": "USA",
        "target": "IDN",
        "direction": "United States → Indonesia",
        "bidirectional": false
      }
    ]
  }
}
```
