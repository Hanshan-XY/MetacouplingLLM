# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "- **Intracoupling — present.** Plantation development, harvesting, processing, domestic consumption, labor, resource use, and environmental change interact within Indonesia. Domestic demand is important: a separate Trase assessment attributes 67% of its assessed deforestation footprint to Indonesian consumption, cautioning against attributing all production impacts to exports. [T1:W1]\n\n- **Pericoupling — present.** Documented exports connect Indonesia with adjacent countries, notably **India and Malaysia**. At the national scale used here, India qualifies through maritime adjacency; Malaysia shares land and maritime boundaries with Indonesia. Actual trade—not adjacency alone—establishes these connections. [T1:W2] [T1:W3]\n\n- **Telecoupling — present.** Exports connect Indonesian production landscapes with distant markets, including **China, Pakistan, the European Union, the United States, and Switzerland**. Foreign policies, purchasing requirements, and certification connect these markets back to Indonesian land management. [T1:4] [T1:W1] [T1:W23]\n\n**Relevant telecoupling categories:** **Trade** is primary; **knowledge transfer** through standards, certification, and technical assistance is also relevant. Development investment and transnational land transfer should be added only when investor origins and actual investment or acquisition flows are established.\n\n**Quantitative reference:** BPS reports 2024 production of **45.44 million tonnes** and palm-oil exports of **22.98 million tonnes worth US$21.62 billion**. These official product totals should not be directly combined with broader industry totals that include additional palm products. [T1:W2]",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia’s palm-oil production–processing–consumption system",
        "human_subsystem": "Independent and company-linked smallholders; plantation workers; private and state estates; traders, mills, refineries, food manufacturers, biodiesel producers; consumers; national and subnational authorities.",
        "natural_subsystem": "Oil-palm plantations, remaining rainforests, peatlands, mineral soils, biodiversity, rivers, groundwater, and carbon stocks.",
        "geographic_scope": "Indonesia nationally, with production concentrated in Sumatra and Kalimantan and additional development pressures in Papua. Producing landscapes and concessions are nested analytical units. [T1:2] [T1:W1]",
        "description": "At this boundary, movements between Indonesian provinces remain **intracoupling**. They would become pericoupling or telecoupling only under a different, subnational system definition."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Plantations → mills → refineries → domestic users or Indonesian export terminals.",
        "description": "Fresh fruit bunches, crude palm oil, refined products, and processing co-products. Only the domestic portions of these movements belong here; international shipment legs appear below."
      },
      {
        "category": "matter",
        "direction": "Farm input stores → plantations → soils and waterways; mills → treatment facilities or receiving environments.",
        "description": "Fertilizers, agrochemicals, nutrients, sediment, and palm-oil mill effluent. Environmental releases depend on management and treatment practices. [T1:1] [T1:W6] [T1:W9]"
      },
      {
        "category": "capital",
        "direction": "Domestic buyers and mills → growers and workers; exporters → Indonesian investments; export-levy fund → biodiesel support.",
        "description": "Crop payments, wages, reinvestment, levies, and subsidies. The cited USDA report describes export levies financing the price difference between biodiesel and fossil diesel. [T1:W17]"
      },
      {
        "category": "energy",
        "direction": "Palm-oil feedstock → biodiesel production → domestic fuel users.",
        "description": "Chemical energy used in transport and other diesel-consuming activities. Renewable feedstock does not automatically imply lower lifecycle emissions. [T1:W6]"
      },
      {
        "category": "information",
        "direction": "Authorities, farmer organizations, mills, and certification programs ↔ Indonesian growers and processors.",
        "description": "Agronomic advice, prices, land records, monitoring results, and compliance information. Reach is uneven: the supplied Sumatra study reports weak communication and limited targeted assistance for independent growers. [T1:W15]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders, workers, and customary landholders**",
        "description": "Make cultivation, employment, and land-use decisions; experience differentiated livelihood and environmental outcomes."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, intermediaries, mills, refineries, and biodiesel firms**",
        "description": "Organize sourcing, processing, investment, and market access."
      },
      {
        "level": "governments / policymakers",
        "name": "**National, provincial, and district authorities**",
        "description": "Regulate permits, land tenure, environmental protection, labor conditions, trade, and biodiesel support."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Farmer organizations, certification bodies, researchers, and rights organizations**",
        "description": "Provide assistance, monitoring, representation, and scrutiny."
      }
    ],
    "causes": {
      "economic": [
        "Income opportunities, crop profitability, domestic food and fuel demand, and export earnings motivate plantation development and processing investment. Historical research connects expansion with higher agricultural returns and household expenditure. [T1:W4]"
      ],
      "political / institutional": [
        "Licensing, tenure arrangements, enforcement, replanting assistance, and biodiesel mandates shape development. Independent growers face barriers involving formal land documentation, credit, and program eligibility. [T1:W14] [T1:W17]"
      ],
      "technological / infrastructural": [
        "Milling and refining capacity enable commercialization; access to seedlings, finance, and replanting support influences productivity. Indonesia’s processing expansion is documented historically, but infrastructure benefits are not equally accessible. [T1:2] [T1:W14]"
      ],
      "hydrological": [
        "Seasonal water availability constrains production in some locations; irrigation can intensify dry-season scarcity. These conditions vary geographically and should not be generalized nationally. [T1:1]"
      ],
      "climatic / atmospheric": [
        "Drought and El Niño can amplify fire risks associated with land management. The 2015 fire crisis involved multiple sectors and cannot be attributed wholly to palm oil. [T1:W22]"
      ],
      "geological / geomorphological": [
        "Peat versus mineral soils strongly affects carbon losses, drainage consequences, and management risks. Land-development decisions therefore produce different outcomes across soil types. [T1:W6]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia—growers, workers, businesses, and public authorities:** Expansion can increase earnings, employment, household expenditure, and government revenue. Historical district-level findings support poverty-reduction benefits, but not universal gains for every household or community. [T1:W4]"
      ],
      "ecological / biological": [
        "**Indonesia—producing landscapes:** Forest conversion and fragmentation damage habitat and biodiversity. Attribution requires temporal care: forest clearing may precede detectable plantation establishment by several years. [T1:1] [T1:W5]",
        "**Indonesia—certified and surrounding landscapes:** Certification can reduce clearing within some supply bases, while indirect effects outside them are spatially heterogeneous. [T1:5]"
      ],
      "cultural / social / demographic": [
        "**Indonesia—workers and neighboring communities:** Benefits coexist with land conflict, dispossession, insecure employment, and gendered occupational risks. These are documented in particular investigations and stakeholder reports, not established as uniform sector-wide conditions. [T1:W19] [T1:W20]",
        "**Indonesia—different livelihood groups:** Certification outcomes vary with prior livelihoods; market-oriented and subsistence-oriented communities have experienced different well-being outcomes. [T1:W13]"
      ],
      "hydrological": [
        "**Indonesia—watershed communities and aquatic environments:** Conversion can alter runoff and nutrient loading. Aceh research reports observational associations with flooding; Kais watershed research models increases in runoff, sediment, nitrogen, and phosphorus. Neither provides a national causal estimate. [T1:W8] [T1:W9]"
      ],
      "climatic / atmospheric": [
        "**Indonesia—production landscapes and emissions sources:** Forest conversion, peat drainage, fires, and processing contribute emissions. Under evaluated conditions, a flux-informed lifecycle study found no greenhouse-gas savings for first-rotation biodiesel established through forest conversion. [T1:W6]"
      ],
      "geological / geomorphological": [
        "**Indonesia—soils and catchments:** Peat subsidence and increased sediment movement can create continuing impacts beyond initial clearing. Their magnitude depends on site conditions and management. [T1:W1] [T1:W9]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia — palm products"
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia — purchase payments",
        "human_subsystem": "Growers, plantation companies, processors, exporters, workers, and trade authorities.",
        "natural_subsystem": "Plantation landscapes, forests, peatlands, soils, and watersheds supporting exported production.",
        "geographic_scope": "Indonesia nationally."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm oil"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — purchase payments",
        "human_subsystem": "Importers, refiners, food manufacturers, consumers, and trade authorities.",
        "natural_subsystem": "Agricultural land and freshwater resources associated with domestic vegetable-oil supply; effects of import substitution are not measured in the supplied evidence.",
        "geographic_scope": "India nationally; adjacency arises through the maritime boundary near the Andaman and Nicobar Islands."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Malaysia — palm products"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Malaysia — purchase payments",
        "human_subsystem": "Palm-product traders, processors, manufacturers, and regulators.",
        "natural_subsystem": "Plantation landscapes, forests, peatlands, soils, and water resources potentially connected through regional sourcing and production.",
        "geographic_scope": "Malaysia nationally, including its land border with Indonesian Kalimantan.",
        "description": "The payment roles are accounting inferences from commercial trade, not independently measured bilateral capital-flow series."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India.",
        "description": "Crude and processed palm products. BPS reports **2.62 million tonnes of crude palm oil** exported to India in 2024—87.39% of Indonesia’s **CPO** export volume, not of all palm-product exports. [T1:W2]"
      },
      {
        "category": "matter",
        "direction": "Indonesia → Malaysia.",
        "description": "Palm products; the industry’s 2025 account reports increased exports to Malaysia but the supplied summary does not provide bilateral tonnage. [T1:W3]"
      },
      {
        "category": "capital",
        "direction": "Indian and Malaysian purchasers → Indonesian suppliers.",
        "description": "Payments for purchases. Partner-specific values and distribution among firms, growers, and workers require additional data. Virtual-water, embodied-energy, and emissions accounts can be attached to these commodity flows, but bilateral environmental footprints are incompletely documented."
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and workers; Indian and Malaysian consumers**",
        "description": "Produce commodities and contribute to final demand."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Exporters, shipping intermediaries, importers, refiners, and manufacturers**",
        "description": "Organize commercial connections."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian, Indian, and Malaysian authorities**",
        "description": "Influence trade conditions, production regulation, and energy policy."
      }
    ],
    "causes": {
      "economic": [
        "Demand for edible oils and industrial inputs creates markets for Indonesian output; prices and processing opportunities influence sourcing. [T1:4] [T1:W2]"
      ],
      "political / institutional": [
        "The retrieved regional account identifies biofuel promotion and investment policy as drivers, particularly relevant to Southeast Asian links. It does not establish which specific policy explains Indonesia–Malaysia shipment changes. [T1:7]"
      ],
      "technological / infrastructural": [
        "Milling, refining, and maritime transport enable exchange. Indonesia’s processing expansion is documented, but the actual ports, routes, and sourcing landscapes serving these partners still need mapping. [T1:2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia—sending system:** Neighboring markets generate sales and income opportunities.",
        "**India and Malaysia—receiving systems:** Imports supply food and industrial inputs. Trade volumes alone do not establish net welfare gains or their distribution. [T1:W2] [T1:W3]"
      ],
      "ecological / biological": [
        "**Indonesia—sending system:** Production serving adjacent buyers carries an attributable share of land-use impacts. Trase provides demand-linked attribution for India; equivalent Malaysia-specific results are not supplied. [T1:W1]"
      ],
      "hydrological": [
        "**Indonesia—sending system:** Water consumption and fertilizer-related pollution associated with exported production occur principally in producing landscapes.",
        "**India and Malaysia—receiving systems:** Any reduction in domestic land or water pressure is a counterfactual requiring analysis, not an automatic import benefit. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia—sending system:** Export-linked production can generate biomass, peat, and processing emissions.",
        "**India and Malaysia—receiving systems:** Consumption-based accounts may allocate part of those emissions to demand, without relocating the physical emission source. Bilateral quantities remain uncertain. [T1:1] [T1:4]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — palm products and origin information"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and overseas requirements",
        "human_subsystem": "Growers, workers, traders, processors, exporters, regulators, and certification participants.",
        "natural_subsystem": "Producing landscapes, forests, peatlands, watersheds, biodiversity, and carbon stocks.",
        "geographic_scope": "Indonesia, with origin-specific analysis needed within producing regions."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — payments and purchasing information",
        "human_subsystem": "Importers, processors, food and industrial manufacturers, consumers, and policymakers.",
        "natural_subsystem": "Domestic oilseed cropland, agricultural soils, and water resources associated with vegetable-oil supply.",
        "geographic_scope": "China nationally. China is specifically identified as a destination for processed Indonesian palm oil. [T1:2]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — payments and purchasing information",
        "human_subsystem": "Importers, refiners, food manufacturers, consumers, and trade authorities.",
        "natural_subsystem": "Agricultural land and irrigation water relevant to domestic edible-oil alternatives.",
        "geographic_scope": "Pakistan nationally. Its importance as an export destination is documented, but receiving-side ecological outcomes are not. [T1:W1]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments, regulations, and buyer requirements",
        "human_subsystem": "Importers, manufacturers, bioenergy businesses, consumers, EU institutions, and member-state regulators.",
        "natural_subsystem": "European agricultural landscapes, biodiversity, and atmospheric conditions potentially affected by oil substitution and fuel use.",
        "geographic_scope": "EU member-state markets; requirements operate partly at EU level. [T1:4] [T1:W25]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States — payments and policy or purchasing signals",
        "human_subsystem": "Importers, food and consumer-product companies, biofuel interests, consumers, and policymakers.",
        "natural_subsystem": "Domestic oilseed cropland and environmental resources potentially affected by substitution among oils.",
        "geographic_scope": "United States nationally. The supplied literature identifies this connection historically; it does not quantify its current origin-specific footprint. [T1:4]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Switzerland — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Switzerland — payments and sustainability-linked market conditions",
        "human_subsystem": "Importers, customs authorities, certification bodies, and consumers.",
        "natural_subsystem": "Agricultural soils and freshwater resources associated with food-system alternatives; changes are unmeasured here.",
        "geographic_scope": "Switzerland nationally. Sustainability-linked preferential imports are documented for 2022. [T1:W23]"
      },
      {
        "role": "spillover",
        "name": "Uncertified sourcing landscapes in Kalimantan — nested certification analysis",
        "human_subsystem": "Uncertified growers and mills, forest-dependent communities, corporate groups, and participants in local land and agricultural markets.",
        "natural_subsystem": "Forest remnants and agricultural mosaics outside certified supply bases.",
        "geographic_scope": "Affected areas of Indonesian Borneo outside the certified units examined in the study summarized by Meyfroidt et al. [T1:5]",
        "boundary_qualification": "These are documented certification spillovers within Indonesia. They become a distinct spillover system in a **nested landscape analysis**; they are not an additional country or international flow. Attribution to a particular distant buyer remains provisional. The supplied evidence does not establish a separate foreign spillover system."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, EU, and United States.",
        "description": "Crude or processed palm products and industrial or biofuel feedstocks. Destination, product composition, and timing differ; a national export total should not be assigned wholly to these distant markets. [T1:2] [T1:4] [T1:W1]"
      },
      {
        "category": "matter",
        "direction": "Indonesia → Switzerland.",
        "description": "The OECD reports 21 tonnes entering under sustainability-linked preferences in 2022 and none under those preferences in 2023–2024. This does **not** mean Switzerland had no palm-oil imports overall. [T1:W23]"
      },
      {
        "category": "capital",
        "direction": "Distant purchasers → Indonesian exporters and upstream suppliers.",
        "description": "Purchase payments and trade revenue. The direction follows commercial accounting; partner-specific amounts and producer shares are not supplied."
      },
      {
        "category": "information",
        "direction": "Overseas regulators, buyers, and certification organizations → Indonesian suppliers.",
        "description": "Product specifications, sustainability standards, due-diligence requirements, and technical guidance. EU rules require production-plot traceability; the cited policy page describes scheduled application, not demonstrated conservation outcomes. [T1:W25]"
      },
      {
        "category": "information",
        "direction": "Indonesian producers and traders → overseas buyers and regulators.",
        "description": "Requested origin records, coordinates, legality documentation, and compliance evidence. A requirement to provide information is not proof of complete implementation. [T1:W25] **Embodied-flow accounting:** Attach virtual-water, embodied-energy, and emissions accounts to the commodity flows. A grey-water footprint represents a modeled dilution requirement—not exported wastewater. Likewise, production emissions generally occur in Indonesia rather than physically traveling inside the oil. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian smallholders and workers; distant consumers**",
        "description": "Participate in production and final demand, with unequal bargaining power."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation groups, intermediaries, exporters, importers, and multinational manufacturers**",
        "description": "Link sourcing decisions to food, cosmetic, industrial, and fuel markets. [T1:4]"
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian authorities and overseas trade, energy, and environmental regulators**",
        "description": "Shape market access, incentives, and compliance conditions."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, other certification bodies, research organizations, and rights organizations**",
        "description": "Develop standards, evaluate outcomes, and identify environmental or labor concerns. [T1:3] [T1:W12] [T1:W21]"
      }
    ],
    "causes": {
      "economic": [
        "International demand for relatively productive vegetable-oil feedstocks and integration into global commodity markets encourage Indonesian production and exports. [T1:4] [T1:W7]"
      ],
      "political / institutional": [
        "Historical foreign bioenergy policies stimulated demand; current sustainability requirements condition market access. These policy periods should not be treated as one unchanged driver. [T1:1] [T1:W25]"
      ],
      "technological / infrastructural": [
        "Refining, processing, shipping, and traceability capacity enable distant exchange. Indonesia’s documented processing expansion helped connect domestic production with processed-product markets. [T1:2]"
      ],
      "cultural / social / demographic": [
        "Dietary and industrial consumption patterns in importing countries contribute to demand. Their relative contributions need destination- and product-specific estimation. [T1:4]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia—sending system:** Distant sales contribute export revenue and upstream earning opportunities.",
        "**Distant receiving systems:** Businesses obtain ingredients and feedstocks, but trade values alone do not measure net welfare, price benefits, or distribution."
      ],
      "ecological / biological": [
        "**Indonesia—sending system:** Export demand is connected to forest conversion and fragmentation through identifiable production and sourcing pathways. Not all Indonesian forest loss is attributable to palm oil, and not all palm-related loss is attributable to exports. [T1:1] [T1:W1] [T1:W5]",
        "**Kalimantan—nested spillover system:** Certification effects outside certified supply bases can be positive or negative. The reviewed study found an insignificant overall net direct-plus-indirect impact relative to total oil-palm deforestation in its study setting; this is not a national finding that certification never works. [T1:5]"
      ],
      "hydrological": [
        "**Indonesia—sending system:** Producing areas bear water-scarcity and fertilizer-pollution burdens associated with exported output.",
        "**Distant receiving systems:** Consumption-based footprints attribute part of these burdens to demand; avoided domestic water use remains unproven without a substitution counterfactual. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia—sending system and distant buyers’ consumption accounts:** Forest and peat conversion can undermine the climate rationale for palm-based fuels. Emission outcomes depend strongly on prior land cover, plantation age, soil, and processing practices. [T1:W6]"
      ],
      "political / institutional": [
        "**Indonesia and EU—sending/receiving relationship:** Sustainability measures reshape market-access conditions and generate trade disputes. The WTO case distinguishes legitimate environmental objectives from discriminatory administration; a trade ruling is not itself evidence of ecological improvement. [T1:W24]"
      ],
      "cultural / social / demographic": [
        "**Indonesia—sending system:** Internationally connected supply chains can transmit labor and rights risks to downstream buyers. Historical investigations document such links, without establishing current sector-wide prevalence. [T1:W21]",
        "**Indonesia—smallholders:** Stricter requirements could create compliance burdens, but existing evidence of weak engagement should not be mislabeled as demonstrated exclusion caused by the EU regulation. [T1:W15]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Demand from adjacent and distant buyers can strengthen plantation, mill, and refinery investment within Indonesia, connecting pericoupling and telecoupling with intracoupling. Historical export-expansion research supports economic and environmental consequences, but domestic demand is also substantial; external buyers cannot be assigned all responsibility for expansion. [T1:W4] [T1:W1]",
    "**Spatial tradeoffs:** Importing systems obtain food and industrial inputs, while Indonesian producing landscapes bear much of the forest, water, and land-use burden. Within Indonesia, growers, workers, customary landholders, and downstream communities may experience different combinations of benefits and costs. A national export surplus therefore does not demonstrate sustainability for every location or social group. [T1:1] [T1:W13] [T1:W19]",
    "**Feedback loops:** Export levies finance domestic biodiesel support, linking international sales to internal energy demand. Higher blending can absorb additional palm oil and increase subsidy requirements; reduced export availability could then affect levy revenue and subsequent policy decisions. The financing structure is documented, while the strength of this loop requires testing; modeled higher-blend scenarios identify significant export and fiscal tradeoffs rather than established realized outcomes. [T1:W17] [T1:W16]"
  ],
  "research_gaps": [
    "**Finalize boundaries, period, and product coverage.** Specify the study years, focal provinces or landscapes, and whether “palm oil” includes CPO, refined oils, kernel oil, biodiesel, and oleochemicals. Keep historical impact estimates, 2024 official statistics, and later industry accounts separate.",
    "**Trace production to final markets.** Link plantation or smallholder locations → intermediaries → mills → refineries → ports → purchasers. This is essential for separating domestic, adjacent-country, and distant-country demand and avoiding allocation of national impacts solely by aggregate export shares.",
    "**Strengthen causal attribution and account for delays.** Test how demand, prices, permits, and infrastructure affect clearing and livelihoods. Include delays between forest loss and plantation establishment, and evaluate effects outside certified areas rather than only within them. [T1:W5] [T1:5]",
    "**Measure distribution, not only averages.** Compare independent and company-linked growers, workers, women, customary landholders, and previously subsistence-oriented communities. Collect prices received, tenure security, debt, wages, occupational exposure, and participation in compliance programs. [T1:W13] [T1:W14] [T1:W20]",
    "**Investigate additional flows before classifying them.** Verify foreign investment origins, land acquisitions, labor migration, and palm-linked transboundary pollution. For haze, source attribution and atmospheric transport evidence are needed; the full costs of Indonesia’s fire crises cannot be assigned to palm oil alone. [T1:W22]",
    "**Evaluate flow-based governance.** Compare combinations of traceability, tenure support, smallholder finance, labor protection, peat safeguards, effluent treatment, and forest protection across producers and buyers. Do not assume that yield gains automatically spare land: modeling shows that greater profitability can encourage expansion unless land-use constraints are effective. [T1:W11]"
  ],
  "evidence_coverage_note": "**Well-supported foundations:** National production and trade figures come from the official BPS publication. Land-use and carbon mechanisms are supported by several distinct sources, including the Rulli analysis, satellite reconstruction, and plantation-flux/lifecycle research. Their periods and methods differ, so they should not be pooled as interchangeable estimates. [T1:W2] [T1:1] [T1:W5] [T1:W6]\n\n**Uneven geographic coverage:** India-bound shipments have official quantitative support; Malaysia-bound trade is supported here by an industry account. Receiving-country ecosystem changes, bilateral environmental allocations, and specific international investment routes are much less documented. Certification spillovers are supported by a review’s summary of a primary study, but not traced to particular overseas buyers. [T1:W2] [T1:W3] [T1:5]\n\n**Inferred without direct measurement:** Reverse payment flows, the proposed natural boundaries of importing CHANS, and parts of the price and financing mechanisms are analytical interpretations rather than measured outcomes in the supplied excerpts. No avoided importer-country water use or additional foreign spillover system is established.\n\n**Source independence and policy limits:** Passages [T1:1], [T1:4], [T1:7], and [T1:8] come from the same Rulli paper, not four independent studies. Regulatory requirements and forecasts also should not be presented as evidence of realized sustainability gains. [T1:W25] [T1:W17]",
  "raw_text": "Your description is broad, so I use **Indonesia’s national palm-oil sector as the provisional focal system**, with producing landscapes nested within it. Which study period and producing regions are you prioritizing? Those choices would refine the boundaries and causal analysis below.\n\nFollowing Liu (2017), the key distinction is **within Indonesia, between Indonesia and adjacent systems, and between Indonesia and distant systems**—not simply domestic versus international activity.\n\n## 1. Coupling Classification\n\n- **Intracoupling — present.** Plantation development, harvesting, processing, domestic consumption, labor, resource use, and environmental change interact within Indonesia. Domestic demand is important: a separate Trase assessment attributes 67% of its assessed deforestation footprint to Indonesian consumption, cautioning against attributing all production impacts to exports. [T1:W1]\n\n- **Pericoupling — present.** Documented exports connect Indonesia with adjacent countries, notably **India and Malaysia**. At the national scale used here, India qualifies through maritime adjacency; Malaysia shares land and maritime boundaries with Indonesia. Actual trade—not adjacency alone—establishes these connections. [T1:W2] [T1:W3]\n\n- **Telecoupling — present.** Exports connect Indonesian production landscapes with distant markets, including **China, Pakistan, the European Union, the United States, and Switzerland**. Foreign policies, purchasing requirements, and certification connect these markets back to Indonesian land management. [T1:4] [T1:W1] [T1:W23]\n\n**Relevant telecoupling categories:** **Trade** is primary; **knowledge transfer** through standards, certification, and technical assistance is also relevant. Development investment and transnational land transfer should be added only when investor origins and actual investment or acquisition flows are established.\n\n**Quantitative reference:** BPS reports 2024 production of **45.44 million tonnes** and palm-oil exports of **22.98 million tonnes worth US$21.62 billion**. These official product totals should not be directly combined with broader industry totals that include additional palm products. [T1:W2]\n\n## 2. Intracoupling Analysis — within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia’s palm-oil production–processing–consumption system**\n\n- **Human subsystem:** Independent and company-linked smallholders; plantation workers; private and state estates; traders, mills, refineries, food manufacturers, biodiesel producers; consumers; national and subnational authorities.\n- **Natural subsystem:** Oil-palm plantations, remaining rainforests, peatlands, mineral soils, biodiversity, rivers, groundwater, and carbon stocks.\n- **Geographic scope:** Indonesia nationally, with production concentrated in Sumatra and Kalimantan and additional development pressures in Papua. Producing landscapes and concessions are nested analytical units. [T1:2] [T1:W1]\n\nAt this boundary, movements between Indonesian provinces remain **intracoupling**. They would become pericoupling or telecoupling only under a different, subnational system definition.\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Plantations → mills → refineries → domestic users or Indonesian export terminals.\n- **Description:** Fresh fruit bunches, crude palm oil, refined products, and processing co-products. Only the domestic portions of these movements belong here; international shipment legs appear below.\n\n**Matter Flow**\n- **Direction:** Farm input stores → plantations → soils and waterways; mills → treatment facilities or receiving environments.\n- **Description:** Fertilizers, agrochemicals, nutrients, sediment, and palm-oil mill effluent. Environmental releases depend on management and treatment practices. [T1:1] [T1:W6] [T1:W9]\n\n**Capital Flow**\n- **Direction:** Domestic buyers and mills → growers and workers; exporters → Indonesian investments; export-levy fund → biodiesel support.\n- **Description:** Crop payments, wages, reinvestment, levies, and subsidies. The cited USDA report describes export levies financing the price difference between biodiesel and fossil diesel. [T1:W17]\n\n**Energy Flow**\n- **Direction:** Palm-oil feedstock → biodiesel production → domestic fuel users.\n- **Description:** Chemical energy used in transport and other diesel-consuming activities. Renewable feedstock does not automatically imply lower lifecycle emissions. [T1:W6]\n\n**Information Flow**\n- **Direction:** Authorities, farmer organizations, mills, and certification programs ↔ Indonesian growers and processors.\n- **Description:** Agronomic advice, prices, land records, monitoring results, and compliance information. Reach is uneven: the supplied Sumatra study reports weak communication and limited targeted assistance for independent growers. [T1:W15]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders, workers, and customary landholders:** Make cultivation, employment, and land-use decisions; experience differentiated livelihood and environmental outcomes.\n- [Firms / traders / corporations] **Plantation companies, intermediaries, mills, refineries, and biodiesel firms:** Organize sourcing, processing, investment, and market access.\n- [Governments / policymakers] **National, provincial, and district authorities:** Regulate permits, land tenure, environmental protection, labor conditions, trade, and biodiesel support.\n- [Organizations / NGOs] **Farmer organizations, certification bodies, researchers, and rights organizations:** Provide assistance, monitoring, representation, and scrutiny.\n\nOil palms are principally treated here as production resources and ecosystem components; the supplied evidence does not require classifying them as active non-human agents.\n\n### 2.4 Causes\n\n**Economic**\n- Income opportunities, crop profitability, domestic food and fuel demand, and export earnings motivate plantation development and processing investment. Historical research connects expansion with higher agricultural returns and household expenditure. [T1:W4]\n\n**Political / Institutional**\n- Licensing, tenure arrangements, enforcement, replanting assistance, and biodiesel mandates shape development. Independent growers face barriers involving formal land documentation, credit, and program eligibility. [T1:W14] [T1:W17]\n\n**Technological / Infrastructural**\n- Milling and refining capacity enable commercialization; access to seedlings, finance, and replanting support influences productivity. Indonesia’s processing expansion is documented historically, but infrastructure benefits are not equally accessible. [T1:2] [T1:W14]\n\n**Hydrological**\n- Seasonal water availability constrains production in some locations; irrigation can intensify dry-season scarcity. These conditions vary geographically and should not be generalized nationally. [T1:1]\n\n**Climatic / Atmospheric**\n- Drought and El Niño can amplify fire risks associated with land management. The 2015 fire crisis involved multiple sectors and cannot be attributed wholly to palm oil. [T1:W22]\n\n**Geological / Geomorphological**\n- Peat versus mineral soils strongly affects carbon losses, drainage consequences, and management risks. Land-development decisions therefore produce different outcomes across soil types. [T1:W6]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia—growers, workers, businesses, and public authorities:** Expansion can increase earnings, employment, household expenditure, and government revenue. Historical district-level findings support poverty-reduction benefits, but not universal gains for every household or community. [T1:W4]\n\n**Ecological / Biological**\n- **Indonesia—producing landscapes:** Forest conversion and fragmentation damage habitat and biodiversity. Attribution requires temporal care: forest clearing may precede detectable plantation establishment by several years. [T1:1] [T1:W5]\n- **Indonesia—certified and surrounding landscapes:** Certification can reduce clearing within some supply bases, while indirect effects outside them are spatially heterogeneous. [T1:5]\n\n**Cultural / Social / Demographic**\n- **Indonesia—workers and neighboring communities:** Benefits coexist with land conflict, dispossession, insecure employment, and gendered occupational risks. These are documented in particular investigations and stakeholder reports, not established as uniform sector-wide conditions. [T1:W19] [T1:W20]\n- **Indonesia—different livelihood groups:** Certification outcomes vary with prior livelihoods; market-oriented and subsistence-oriented communities have experienced different well-being outcomes. [T1:W13]\n\n**Hydrological**\n- **Indonesia—watershed communities and aquatic environments:** Conversion can alter runoff and nutrient loading. Aceh research reports observational associations with flooding; Kais watershed research models increases in runoff, sediment, nitrogen, and phosphorus. Neither provides a national causal estimate. [T1:W8] [T1:W9]\n\n**Climatic / Atmospheric**\n- **Indonesia—production landscapes and emissions sources:** Forest conversion, peat drainage, fires, and processing contribute emissions. Under evaluated conditions, a flux-informed lifecycle study found no greenhouse-gas savings for first-rotation biodiesel established through forest conversion. [T1:W6]\n\n**Geological / Geomorphological**\n- **Indonesia—soils and catchments:** Peat subsidence and increased sediment movement can create continuing impacts beyond initial clearing. Their magnitude depends on site conditions and management. [T1:W1] [T1:W9]\n\n## 3. Pericoupling Analysis — adjacent systems\n\n### 3.1 Systems Identification\n\n**Sending System (adjacent): Indonesia — palm products**\n**Receiving System (adjacent): Indonesia — purchase payments**\n\n- **Human subsystem:** Growers, plantation companies, processors, exporters, workers, and trade authorities.\n- **Natural subsystem:** Plantation landscapes, forests, peatlands, soils, and watersheds supporting exported production.\n- **Geographic scope:** Indonesia nationally.\n\n**Receiving System (adjacent): India — palm oil**\n**Sending System (adjacent): India — purchase payments**\n\n- **Human subsystem:** Importers, refiners, food manufacturers, consumers, and trade authorities.\n- **Natural subsystem:** Agricultural land and freshwater resources associated with domestic vegetable-oil supply; effects of import substitution are not measured in the supplied evidence.\n- **Geographic scope:** India nationally; adjacency arises through the maritime boundary near the Andaman and Nicobar Islands.\n\n**Receiving System (adjacent): Malaysia — palm products**\n**Sending System (adjacent): Malaysia — purchase payments**\n\n- **Human subsystem:** Palm-product traders, processors, manufacturers, and regulators.\n- **Natural subsystem:** Plantation landscapes, forests, peatlands, soils, and water resources potentially connected through regional sourcing and production.\n- **Geographic scope:** Malaysia nationally, including its land border with Indonesian Kalimantan.\n\nThe payment roles are accounting inferences from commercial trade, not independently measured bilateral capital-flow series.\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India.\n- **Description:** Crude and processed palm products. BPS reports **2.62 million tonnes of crude palm oil** exported to India in 2024—87.39% of Indonesia’s **CPO** export volume, not of all palm-product exports. [T1:W2]\n\n**Matter Flow**\n- **Direction:** Indonesia → Malaysia.\n- **Description:** Palm products; the industry’s 2025 account reports increased exports to Malaysia but the supplied summary does not provide bilateral tonnage. [T1:W3]\n\n**Capital Flow**\n- **Direction:** Indian and Malaysian purchasers → Indonesian suppliers.\n- **Description:** Payments for purchases. Partner-specific values and distribution among firms, growers, and workers require additional data.\n\nVirtual-water, embodied-energy, and emissions accounts can be attached to these commodity flows, but bilateral environmental footprints are incompletely documented.\n\n### 3.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers; Indian and Malaysian consumers:** Produce commodities and contribute to final demand.\n- [Firms / traders / corporations] **Exporters, shipping intermediaries, importers, refiners, and manufacturers:** Organize commercial connections.\n- [Governments / policymakers] **Indonesian, Indian, and Malaysian authorities:** Influence trade conditions, production regulation, and energy policy.\n\n### 3.4 Causes\n\n**Economic**\n- Demand for edible oils and industrial inputs creates markets for Indonesian output; prices and processing opportunities influence sourcing. [T1:4] [T1:W2]\n\n**Political / Institutional**\n- The retrieved regional account identifies biofuel promotion and investment policy as drivers, particularly relevant to Southeast Asian links. It does not establish which specific policy explains Indonesia–Malaysia shipment changes. [T1:7]\n\n**Technological / Infrastructural**\n- Milling, refining, and maritime transport enable exchange. Indonesia’s processing expansion is documented, but the actual ports, routes, and sourcing landscapes serving these partners still need mapping. [T1:2]\n\n### 3.5 Effects\n\n**Economic**\n- **Indonesia—sending system:** Neighboring markets generate sales and income opportunities.\n- **India and Malaysia—receiving systems:** Imports supply food and industrial inputs. Trade volumes alone do not establish net welfare gains or their distribution. [T1:W2] [T1:W3]\n\n**Ecological / Biological**\n- **Indonesia—sending system:** Production serving adjacent buyers carries an attributable share of land-use impacts. Trase provides demand-linked attribution for India; equivalent Malaysia-specific results are not supplied. [T1:W1]\n\n**Hydrological**\n- **Indonesia—sending system:** Water consumption and fertilizer-related pollution associated with exported production occur principally in producing landscapes.\n- **India and Malaysia—receiving systems:** Any reduction in domestic land or water pressure is a counterfactual requiring analysis, not an automatic import benefit. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia—sending system:** Export-linked production can generate biomass, peat, and processing emissions.\n- **India and Malaysia—receiving systems:** Consumption-based accounts may allocate part of those emissions to demand, without relocating the physical emission source. Bilateral quantities remain uncertain. [T1:1] [T1:4]\n\n## 4. Telecoupling Analysis — distant systems\n\n### 4.1 Systems Identification\n\nRoles follow individual flows, as emphasized by Liu et al. (2013). The receiving-system natural components below are **proposed CHANS boundaries**, not claims that imports have demonstrably changed those ecosystems.\n\n**Sending System (distant): Indonesia — palm products and origin information**\n**Receiving System (distant): Indonesia — payments and overseas requirements**\n\n- **Human subsystem:** Growers, workers, traders, processors, exporters, regulators, and certification participants.\n- **Natural subsystem:** Producing landscapes, forests, peatlands, watersheds, biodiversity, and carbon stocks.\n- **Geographic scope:** Indonesia, with origin-specific analysis needed within producing regions.\n\n**Receiving System (distant): China — palm products**\n**Sending System (distant): China — payments and purchasing information**\n\n- **Human subsystem:** Importers, processors, food and industrial manufacturers, consumers, and policymakers.\n- **Natural subsystem:** Domestic oilseed cropland, agricultural soils, and water resources associated with vegetable-oil supply.\n- **Geographic scope:** China nationally. China is specifically identified as a destination for processed Indonesian palm oil. [T1:2]\n\n**Receiving System (distant): Pakistan — palm products**\n**Sending System (distant): Pakistan — payments and purchasing information**\n\n- **Human subsystem:** Importers, refiners, food manufacturers, consumers, and trade authorities.\n- **Natural subsystem:** Agricultural land and irrigation water relevant to domestic edible-oil alternatives.\n- **Geographic scope:** Pakistan nationally. Its importance as an export destination is documented, but receiving-side ecological outcomes are not. [T1:W1]\n\n**Receiving System (distant): European Union — palm products**\n**Sending System (distant): European Union — payments, regulations, and buyer requirements**\n\n- **Human subsystem:** Importers, manufacturers, bioenergy businesses, consumers, EU institutions, and member-state regulators.\n- **Natural subsystem:** European agricultural landscapes, biodiversity, and atmospheric conditions potentially affected by oil substitution and fuel use.\n- **Geographic scope:** EU member-state markets; requirements operate partly at EU level. [T1:4] [T1:W25]\n\n**Receiving System (distant): United States — palm products**\n**Sending System (distant): United States — payments and policy or purchasing signals**\n\n- **Human subsystem:** Importers, food and consumer-product companies, biofuel interests, consumers, and policymakers.\n- **Natural subsystem:** Domestic oilseed cropland and environmental resources potentially affected by substitution among oils.\n- **Geographic scope:** United States nationally. The supplied literature identifies this connection historically; it does not quantify its current origin-specific footprint. [T1:4]\n\n**Receiving System (distant): Switzerland — palm products**\n**Sending System (distant): Switzerland — payments and sustainability-linked market conditions**\n\n- **Human subsystem:** Importers, customs authorities, certification bodies, and consumers.\n- **Natural subsystem:** Agricultural soils and freshwater resources associated with food-system alternatives; changes are unmeasured here.\n- **Geographic scope:** Switzerland nationally. Sustainability-linked preferential imports are documented for 2022. [T1:W23]\n\n**Spillover System: Uncertified sourcing landscapes in Kalimantan — nested certification analysis**\n\n- **Human subsystem:** Uncertified growers and mills, forest-dependent communities, corporate groups, and participants in local land and agricultural markets.\n- **Natural subsystem:** Forest remnants and agricultural mosaics outside certified supply bases.\n- **Geographic scope:** Affected areas of Indonesian Borneo outside the certified units examined in the study summarized by Meyfroidt et al. [T1:5]\n\n**Boundary qualification:** These are documented certification spillovers within Indonesia. They become a distinct spillover system in a **nested landscape analysis**; they are not an additional country or international flow. Attribution to a particular distant buyer remains provisional. The supplied evidence does not establish a separate foreign spillover system.\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, EU, and United States.\n- **Description:** Crude or processed palm products and industrial or biofuel feedstocks. Destination, product composition, and timing differ; a national export total should not be assigned wholly to these distant markets. [T1:2] [T1:4] [T1:W1]\n\n**Matter Flow**\n- **Direction:** Indonesia → Switzerland.\n- **Description:** The OECD reports 21 tonnes entering under sustainability-linked preferences in 2022 and none under those preferences in 2023–2024. This does **not** mean Switzerland had no palm-oil imports overall. [T1:W23]\n\n**Capital Flow**\n- **Direction:** Distant purchasers → Indonesian exporters and upstream suppliers.\n- **Description:** Purchase payments and trade revenue. The direction follows commercial accounting; partner-specific amounts and producer shares are not supplied.\n\n**Information Flow**\n- **Direction:** Overseas regulators, buyers, and certification organizations → Indonesian suppliers.\n- **Description:** Product specifications, sustainability standards, due-diligence requirements, and technical guidance. EU rules require production-plot traceability; the cited policy page describes scheduled application, not demonstrated conservation outcomes. [T1:W25]\n\n**Information Flow**\n- **Direction:** Indonesian producers and traders → overseas buyers and regulators.\n- **Description:** Requested origin records, coordinates, legality documentation, and compliance evidence. A requirement to provide information is not proof of complete implementation. [T1:W25]\n\n**Embodied-flow accounting:** Attach virtual-water, embodied-energy, and emissions accounts to the commodity flows. A grey-water footprint represents a modeled dilution requirement—not exported wastewater. Likewise, production emissions generally occur in Indonesia rather than physically traveling inside the oil. [T1:1] [T1:4]\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian smallholders and workers; distant consumers:** Participate in production and final demand, with unequal bargaining power.\n- [Firms / traders / corporations] **Plantation groups, intermediaries, exporters, importers, and multinational manufacturers:** Link sourcing decisions to food, cosmetic, industrial, and fuel markets. [T1:4]\n- [Governments / policymakers] **Indonesian authorities and overseas trade, energy, and environmental regulators:** Shape market access, incentives, and compliance conditions.\n- [Organizations / NGOs] **RSPO, other certification bodies, research organizations, and rights organizations:** Develop standards, evaluate outcomes, and identify environmental or labor concerns. [T1:3] [T1:W12] [T1:W21]\n\n### 4.4 Causes\n\n**Economic**\n- International demand for relatively productive vegetable-oil feedstocks and integration into global commodity markets encourage Indonesian production and exports. [T1:4] [T1:W7]\n\n**Political / Institutional**\n- Historical foreign bioenergy policies stimulated demand; current sustainability requirements condition market access. These policy periods should not be treated as one unchanged driver. [T1:1] [T1:W25]\n\n**Technological / Infrastructural**\n- Refining, processing, shipping, and traceability capacity enable distant exchange. Indonesia’s documented processing expansion helped connect domestic production with processed-product markets. [T1:2]\n\n**Cultural / Social / Demographic**\n- Dietary and industrial consumption patterns in importing countries contribute to demand. Their relative contributions need destination- and product-specific estimation. [T1:4]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia—sending system:** Distant sales contribute export revenue and upstream earning opportunities.\n- **Distant receiving systems:** Businesses obtain ingredients and feedstocks, but trade values alone do not measure net welfare, price benefits, or distribution.\n\n**Ecological / Biological**\n- **Indonesia—sending system:** Export demand is connected to forest conversion and fragmentation through identifiable production and sourcing pathways. Not all Indonesian forest loss is attributable to palm oil, and not all palm-related loss is attributable to exports. [T1:1] [T1:W1] [T1:W5]\n- **Kalimantan—nested spillover system:** Certification effects outside certified supply bases can be positive or negative. The reviewed study found an insignificant overall net direct-plus-indirect impact relative to total oil-palm deforestation in its study setting; this is not a national finding that certification never works. [T1:5]\n\n**Hydrological**\n- **Indonesia—sending system:** Producing areas bear water-scarcity and fertilizer-pollution burdens associated with exported output.\n- **Distant receiving systems:** Consumption-based footprints attribute part of these burdens to demand; avoided domestic water use remains unproven without a substitution counterfactual. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia—sending system and distant buyers’ consumption accounts:** Forest and peat conversion can undermine the climate rationale for palm-based fuels. Emission outcomes depend strongly on prior land cover, plantation age, soil, and processing practices. [T1:W6]\n\n**Political / Institutional**\n- **Indonesia and EU—sending/receiving relationship:** Sustainability measures reshape market-access conditions and generate trade disputes. The WTO case distinguishes legitimate environmental objectives from discriminatory administration; a trade ruling is not itself evidence of ecological improvement. [T1:W24]\n\n**Cultural / Social / Demographic**\n- **Indonesia—sending system:** Internationally connected supply chains can transmit labor and rights risks to downstream buyers. Historical investigations document such links, without establishing current sector-wide prevalence. [T1:W21]\n- **Indonesia—smallholders:** Stricter requirements could create compliance burdens, but existing evidence of weak engagement should not be mislabeled as demonstrated exclusion caused by the EU regulation. [T1:W15]\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Demand from adjacent and distant buyers can strengthen plantation, mill, and refinery investment within Indonesia, connecting pericoupling and telecoupling with intracoupling. Historical export-expansion research supports economic and environmental consequences, but domestic demand is also substantial; external buyers cannot be assigned all responsibility for expansion. [T1:W4] [T1:W1]\n\n- **Spatial tradeoffs:** Importing systems obtain food and industrial inputs, while Indonesian producing landscapes bear much of the forest, water, and land-use burden. Within Indonesia, growers, workers, customary landholders, and downstream communities may experience different combinations of benefits and costs. A national export surplus therefore does not demonstrate sustainability for every location or social group. [T1:1] [T1:W13] [T1:W19]\n\n- **Feedback loops:** Export levies finance domestic biodiesel support, linking international sales to internal energy demand. Higher blending can absorb additional palm oil and increase subsidy requirements; reduced export availability could then affect levy revenue and subsequent policy decisions. The financing structure is documented, while the strength of this loop requires testing; modeled higher-blend scenarios identify significant export and fiscal tradeoffs rather than established realized outcomes. [T1:W17] [T1:W16]\n\n## 6. Research Gaps and Suggestions\n\n1. **Finalize boundaries, period, and product coverage.** Specify the study years, focal provinces or landscapes, and whether “palm oil” includes CPO, refined oils, kernel oil, biodiesel, and oleochemicals. Keep historical impact estimates, 2024 official statistics, and later industry accounts separate.\n\n2. **Trace production to final markets.** Link plantation or smallholder locations → intermediaries → mills → refineries → ports → purchasers. This is essential for separating domestic, adjacent-country, and distant-country demand and avoiding allocation of national impacts solely by aggregate export shares.\n\n3. **Strengthen causal attribution and account for delays.** Test how demand, prices, permits, and infrastructure affect clearing and livelihoods. Include delays between forest loss and plantation establishment, and evaluate effects outside certified areas rather than only within them. [T1:W5] [T1:5]\n\n4. **Measure distribution, not only averages.** Compare independent and company-linked growers, workers, women, customary landholders, and previously subsistence-oriented communities. Collect prices received, tenure security, debt, wages, occupational exposure, and participation in compliance programs. [T1:W13] [T1:W14] [T1:W20]\n\n5. **Investigate additional flows before classifying them.** Verify foreign investment origins, land acquisitions, labor migration, and palm-linked transboundary pollution. For haze, source attribution and atmospheric transport evidence are needed; the full costs of Indonesia’s fire crises cannot be assigned to palm oil alone. [T1:W22]\n\n6. **Evaluate flow-based governance.** Compare combinations of traceability, tenure support, smallholder finance, labor protection, peat safeguards, effluent treatment, and forest protection across producers and buyers. Do not assume that yield gains automatically spare land: modeling shows that greater profitability can encourage expansion unless land-use constraints are effective. [T1:W11]\n\n## 7. Evidence Coverage\n\n**Well-supported foundations:** National production and trade figures come from the official BPS publication. Land-use and carbon mechanisms are supported by several distinct sources, including the Rulli analysis, satellite reconstruction, and plantation-flux/lifecycle research. Their periods and methods differ, so they should not be pooled as interchangeable estimates. [T1:W2] [T1:1] [T1:W5] [T1:W6]\n\n**Uneven geographic coverage:** India-bound shipments have official quantitative support; Malaysia-bound trade is supported here by an industry account. Receiving-country ecosystem changes, bilateral environmental allocations, and specific international investment routes are much less documented. Certification spillovers are supported by a review’s summary of a primary study, but not traced to particular overseas buyers. [T1:W2] [T1:W3] [T1:5]\n\n**Inferred without direct measurement:** Reverse payment flows, the proposed natural boundaries of importing CHANS, and parts of the price and financing mechanisms are analytical interpretations rather than measured outcomes in the supplied excerpts. No avoided importer-country water use or additional foreign spillover system is established.\n\n**Source independence and policy limits:** Passages [T1:1], [T1:4], [T1:7], and [T1:8] come from the same Rulli paper, not four independent studies. Regulatory requirements and forecasts also should not be presented as evidence of realized sustainability gains. [T1:W25] [T1:W17]",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ Malaysia (MYS): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ Switzerland (CHE): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
    "core_subnational_regions": "Aceh",
    "note": "LLM classification is consistent with the coupling database."
  },
  "map_data": {
    "focal_country": "IDN",
    "adm1_region": null,
    "mentioned_adm1_regions": [],
    "receiving_countries": [
      "IND",
      "MYS",
      "CHN",
      "PAK",
      "USA",
      "CHE"
    ],
    "spillover_countries": [],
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
        "target": "MYS",
        "direction": "Indonesia → Malaysia",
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
        "target": "CHE",
        "direction": "Indonesia → Switzerland",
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
        "source": "MYS",
        "target": "IDN",
        "direction": "Malaysia → Indonesia",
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
        "source": "CHE",
        "target": "IDN",
        "direction": "Switzerland → Indonesia",
        "bidirectional": false
      },
      {
        "category": "information",
        "source": "IDN",
        "target": "CHN",
        "direction": "Bidirectional (Indonesia ↔ China)",
        "bidirectional": true
      },
      {
        "category": "information",
        "source": "IDN",
        "target": "PAK",
        "direction": "Bidirectional (Indonesia ↔ Pakistan)",
        "bidirectional": true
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
        "source": "IDN",
        "target": "USA",
        "direction": "Bidirectional (Indonesia ↔ United States)",
        "bidirectional": true
      },
      {
        "category": "information",
        "source": "IDN",
        "target": "CHE",
        "direction": "Bidirectional (Indonesia ↔ Switzerland)",
        "bidirectional": true
      }
    ]
  }
}
```
