# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "**Indonesia’s palm oil sector involves all three coupling types.** Sustainability cannot be assessed from export earnings or plantation yields alone: the analysis must connect economic benefits with environmental impacts, distributional outcomes, and governance.\n\nI use **Indonesia as the national focal system**. Interactions within Indonesia—including between provinces—are therefore intracoupling at this resolution. Study years, provincial priorities, and sustainability indicators remain to be clarified.\n\n- **Intracoupling:** Plantation establishment, farming, milling, domestic consumption, employment, land governance, and ecosystem change connect human and natural subsystems within Indonesia.\n- **Pericoupling:** Indonesia exports palm oil to **India**, which the supplied adjacency database classifies as a maritime neighbor. Actual exports independently establish the connection; adjacency alone would not suffice. Under this boundary convention, Indonesia–India trade is pericoupling, despite its long shipping routes. [T1:W2]\n- **Telecoupling:** Exports connect Indonesia with nonadjacent importing systems, including **China, Pakistan, the European Union, and the United States**. Switzerland provides a smaller, specifically documented example. Payments and regulatory information connect these systems in the reverse direction. [T1:4] [T1:W21]\n\nThe principal category from Liu et al.’s (2013) list is **trade**. Certification and regulatory information accompany that trade; commercial payments should not automatically be classified as development investment or conservation investment.\n\n**Quantitative baseline:** BPS reports 47.08 million tonnes of Indonesian crude palm oil production in 2023, alongside 27.54 million tonnes of palm oil exports worth US$24.01 billion. These statistics cover different product groupings and should not be treated as a simple production–export balance. [T1:W2]",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia’s palm oil production, processing, consumption, and governance system",
        "human_subsystem": "Independent and company-linked smallholders; plantation workers; Indigenous and other local communities; private and state estates; mills, refiners, food and biodiesel businesses; national and subnational governments; certification bodies and civil society.",
        "natural_subsystem": "Oil palm agroecosystems, remaining tropical forests, peatlands, biodiversity, soils, rivers, groundwater, and plantation-associated habitats.",
        "geographic_scope": "Indonesia nationally, with production concentrated in Sumatra and Kalimantan and additional development elsewhere. Smallholders managed 42.29% of recorded plantation area in 2023, making their circumstances central rather than peripheral to sustainability analysis. [T1:2] [T1:W2]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Plantations → Indonesian mills → refineries, domestic users, and export ports.",
        "description": "Fresh fruit bunches, crude palm oil, and processed products. Only the movement before crossing Indonesia’s boundary is intracoupling; subsequent exports belong in the relevant external coupling section."
      },
      {
        "category": "matter",
        "direction": "Fertilized fields and mill-effluent systems → Indonesian soils and waterways.",
        "description": "Nutrients, sediment, and organic wastes. Their magnitude depends on land cover, fertilizer practices, riparian protection, and wastewater treatment. [T1:W7] [T1:W10]"
      },
      {
        "category": "capital",
        "direction": "Indonesian processors and buyers → growers, workers, and service providers; levy-funded institutions → biodiesel support and smallholder replanting.",
        "description": "Crop payments, wages, domestic purchases, subsidies, and reinvestment. Export receipts can subsequently support these internal flows, but their distribution must be measured rather than assumed. Export levies finance biodiesel subsidies and replanting, among other activities. [T1:W21]"
      },
      {
        "category": "energy",
        "direction": "Indonesian palm-based biodiesel producers → domestic fuel distribution and transport.",
        "description": "Energy supplied through palm-based biodiesel. Indonesia increased its biodiesel blend requirement to 40% in January 2025, according to the OECD’s 2025 review. [T1:W21]"
      },
      {
        "category": "information",
        "direction": "Indonesian regulators, researchers, certification implementers, and firms ↔ growers and mills.",
        "description": "Agronomic recommendations, land documentation, monitoring information, certification requirements, and traceability data. The 2025 ISPO regulation establishes expanded certification coverage and information-sharing arrangements; actual implementation requires separate assessment. [T1:W12] [T1:W22]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders, workers, and local communities**",
        "description": "Make cultivation, labor, investment, and livelihood decisions and negotiate—or contest—access to land."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Estates, mills, refiners, and biodiesel companies**",
        "description": "Determine sourcing, processing, employment conditions, and investment."
      },
      {
        "level": "governments / policymakers",
        "name": "**National and subnational authorities**",
        "description": "Regulate land allocation, labor, environmental protection, certification, and levy expenditure."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Farmer organizations, certification bodies, NGOs, and research institutions**",
        "description": "Support training, monitoring, representation, research, and accountability."
      },
      {
        "level": "non-human agents",
        "name": "**Oil palms**",
        "description": "Their biological responses to nutrients and management actively mediate productivity and input requirements; this role is more specific than simply identifying the crop as a resource. [T1:W12]"
      }
    ],
    "causes": {
      "economic": [
        "Expected returns, agricultural employment, household livelihood needs, and domestic demand encourage cultivation and processing. Historical plantation expansion and forest loss were associated with palm oil prices. [T1:W3] [T1:W4]"
      ],
      "political / institutional": [
        "Biodiesel mandates, export-levy financing, land-allocation arrangements, and certification requirements shape production incentives.",
        "Weak tenure protection and inadequate consultation have contributed to dispossession in documented community cases. [T1:W15] [T1:W21] [T1:W22]"
      ],
      "technological / infrastructural": [
        "Milling and refining capacity enable production to reach markets. Agronomic practices and wastewater-treatment technologies influence output, profits, and emissions. [T1:2] [T1:W7] [T1:W12]"
      ],
      "hydrological": [
        "Water availability and drainage influence plantation management. Where irrigation occurs, dry-season withdrawals can increase local scarcity; peat drainage also changes water conditions and emissions. [T1:1] [T1:W7]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia—producing districts and households:** Historical research finds faster poverty reduction, higher agricultural labor returns, and increased local public revenues associated with expansion. These benefits are not equivalent to a comprehensive net-welfare assessment. [T1:W3]",
        "**Participating smallholders:** Improved agronomy increased profits by approximately 20% in a four-year field comparison; this finding should not be generalized to every producer. [T1:W12]"
      ],
      "ecological / biological": [
        "**Indonesia—forest and plantation landscapes:** Oil palm expansion has caused forest conversion and fragmentation. One national reconstruction found that 3.09 million hectares of forest lost during 2001–2019 ultimately became oil palm plantations. [T1:1] [T1:W4]",
        "**Managed plantations:** Tree-island enrichment improved biodiversity and ecosystem functioning in a Sumatran experiment without reducing landscape-scale oil palm yield. It does not substitute for protecting remaining forests. [T1:W11]",
        "**National demand attribution:** The supplied Trase summary attributes 67% of assessed 2024 deforestation exposure to domestic demand. This is a lagged exposure indicator—not a statement that domestic demand caused 67% of new clearing in 2024. [T1:W1]"
      ],
      "cultural / social / demographic": [
        "**Some smallholder households:** Oil palm income has supported nutrition and education expenditure. [T1:W14]",
        "**Investigated Indigenous communities and plantation workers:** Documented cases include customary-land loss, cultural disruption, hazardous work, child labor, and gender inequalities. These investigations establish serious case-specific problems, not national prevalence rates. [T1:W15] [T1:W16]"
      ],
      "hydrological": [
        "**Kais River watershed:** A modeling study estimated 21% higher surface runoff and approximately 144% higher total phosphorus following plantation establishment. These are watershed-specific modeled changes, not nationwide measurements. [T1:W10]"
      ],
      "climatic / atmospheric": [
        "**Indonesia—plantations and mills:** Forest conversion, peat-related processes, and mill effluent generate greenhouse gases. Measurements confirm methane emissions from some Indonesian mills. [T1:W7] [T1:W8]",
        "**Biodiesel production:** Climate performance depends strongly on previous land use and management. The assessed first-rotation, forest-conversion pathway exceeded fossil-diesel emissions; more favorable second-rotation and degraded-land results were modeled scenarios. [T1:W7]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia—palm oil"
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia—commercial payments",
        "human_subsystem": "Growers, workers, mills, exporters, and authorities governing production and export taxation.",
        "natural_subsystem": "Plantation landscapes, forests, peatlands, soils, and watersheds supplying exported production.",
        "geographic_scope": "Indonesia; the specific Indian-market sourcing areas remain unidentified."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India—palm oil"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India—commercial payments",
        "human_subsystem": "Palm oil importers, processors, industrial users, consumers, and trade authorities.",
        "natural_subsystem": "Domestic agricultural land, soils, and water resources potentially affected by imported-versus-domestically-produced vegetable oil choices. Such environmental responses are not measured in the supplied evidence.",
        "geographic_scope": "India nationally."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India.",
        "description": "Palm oil products. BPS reports that India received **86.71% of Indonesia’s crude palm oil export volume in 2023**—not 86.71% of all palm oil products or Indonesian production. [T1:W2] **Embodied attributes:** Production-related water use, pollution footprints, and emissions can be allocated to this trade. These are accounting attributes; they are not additional shipments of water or CO₂. [T1:1]"
      },
      {
        "category": "capital",
        "direction": "Indian buyers → Indonesian exporters.",
        "description": "Commercial payments corresponding to the recorded trade. The supplied passages do not provide a bilateral payment total or establish how much ultimately reaches growers and workers."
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
        "name": "**Indonesian exporters and Indian importers/processors**",
        "description": "Arrange purchases, prices, sourcing, and logistics."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian and Indian trade authorities**",
        "description": "Govern market access and trade conditions; specific Indian policy effects require additional evidence."
      }
    ],
    "causes": {
      "economic": [
        "Indian dietary and industrial demand connects Indonesian production with neighboring-country consumption. [T1:4]"
      ],
      "political / institutional": [
        "Indonesia’s export taxes and levies influence producer prices and the allocation of revenue between exporting and domestic uses. [T1:W21]"
      ],
      "technological / infrastructural": [
        "Mills, refineries, and freight systems make the exchange possible. The supplied evidence establishes processing capacity but does not identify India-specific shipping routes or sourcing networks. [T1:2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Export receipts support commercial activity, although India-specific effects on employment, household income, and fiscal revenue are not isolated.",
        "**India:** Imports supply vegetable oil and industrial inputs. Consumer-price and welfare effects require an explicit counterfactual."
      ],
      "ecological / biological": [
        "**Indonesia:** Production serving Indian demand can carry forest-conversion and fragmentation burdens. Their magnitude cannot be assigned from export shares alone: farm-level sourcing and land-use histories are needed. [T1:1]",
        "**India:** Whether imports reduce domestic agricultural expansion or instead change consumption and substitution patterns remains unresolved."
      ],
      "hydrological": [
        "**Indonesian sourcing watersheds:** Fertilizer-related pollution and, where applicable, seasonal water stress remain in producing landscapes while their footprints can be associated with consumption in India. No India-specific footprint is quantified here. [T1:1]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia—palm oil"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia—payments and external requirements",
        "human_subsystem": "Export-oriented growers, plantation workers, estates, mills, refiners, traders, and regulators.",
        "natural_subsystem": "Export-supplying agroecosystems, forests, peatlands, soils, and watersheds.",
        "geographic_scope": "Indonesia, particularly producing landscapes in Sumatra and Kalimantan. [T1:1] [T1:2]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China—palm oil"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China—purchase payments and demand information",
        "human_subsystem": "Importers, processors, industrial users, and consumers; China is specifically identified as a destination for processed Indonesian palm oil.",
        "natural_subsystem": "Agricultural land, soils, and freshwater resources potentially affected by vegetable-oil sourcing and substitution.",
        "geographic_scope": "China nationally. [T1:2]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union—palm oil products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union—payments and regulatory information",
        "human_subsystem": "Food, cosmetics, and biofuel businesses; consumers; certification organizations; EU and member-state regulators.",
        "natural_subsystem": "Agricultural ecosystems, soils, and water resources relevant to alternative oil production, alongside environmental consequences of fuel choices.",
        "geographic_scope": "EU member states, excluding Switzerland. [T1:4] [T1:W24]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan—palm oil"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan—purchase payments",
        "human_subsystem": "Importers, refiners, industrial users, and consumers.",
        "natural_subsystem": "Domestic agricultural land, soils, and water resources potentially affected by imported oil availability.",
        "geographic_scope": "Pakistan nationally. Its receiving role is documented, but environmental effects within Pakistan are not quantified. [T1:4]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States—palm oil products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States—payments and policy information",
        "human_subsystem": "Importers, food and cosmetic industries, biofuel-related businesses, consumers, and policymakers.",
        "natural_subsystem": "Agricultural ecosystems, soils, and freshwater resources potentially implicated in vegetable-oil substitution.",
        "geographic_scope": "United States; the supplied literature describes its historical receiving and bioenergy-policy roles. [T1:4]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Switzerland—palm oil"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Switzerland—payments and market-access requirements",
        "human_subsystem": "Importers, certification organizations, consumers, and trade authorities.",
        "natural_subsystem": "Agricultural land, soils, and water resources relevant to alternative sourcing choices; impacts are unmeasured here.",
        "geographic_scope": "Switzerland. The documented preferential arrangement admitted 21 tonnes in 2022; this is not a measure of all Swiss palm oil imports. [T1:W21]"
      },
      {
        "role": "spillover",
        "name": "Pakistan—candidate role relative to changes in Indonesia–EU trade",
        "human_subsystem": "Pakistani importers, refiners, consumers, and domestic oilseed producers could be indirectly affected by changes in international availability, sourcing, or prices.",
        "natural_subsystem": "Domestic oilseed-growing land, soils, and water resources could respond if altered import conditions change local cultivation.",
        "geographic_scope": "Pakistan nationally.",
        "evidence_status": "Pakistan’s direct-import role is established. Its additional spillover role is a **hypothesis**, motivated by the supplied discussion of displaced buyers and trade reallocation—not a demonstrated Pakistan-specific consequence of EU policy. [T1:4] [T1:8]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, EU, United States, and Switzerland.",
        "description": "Crude or processed palm oil and relevant derived products; product composition differs among destinations. China’s processed-oil connection and Switzerland’s limited preferential imports have specific support. [T1:2] [T1:4] [T1:W21] **Embodied attributes:** Virtual water use, carbon footprints, and grey water footprints connect consumption with Indonesian production pressures. A grey water footprint is a pollution-assimilation indicator, not a physical volume of wastewater exported abroad. [T1:1]"
      },
      {
        "category": "capital",
        "direction": "Distant importing businesses → Indonesian exporters.",
        "description": "Purchase payments. National export revenue includes pericoupled trade with India, so it must not be presented as a telecoupling-only total. Bilateral values and domestic revenue distribution require additional data. [T1:W2]"
      },
      {
        "category": "energy",
        "direction": "Indonesian palm-based feedstocks → importing biofuel systems.",
        "description": "Chemical energy carried in palm-based feedstocks. The literature identifies foreign bioenergy demand, but not every palm oil shipment is an energy flow in its final use. [T1:4]"
      },
      {
        "category": "information",
        "direction": "Foreign policymakers, buyers, and certification bodies → Indonesian firms and producers; producers and suppliers → buyers.",
        "description": "Renewable-energy policy signals, sustainability requirements, sourcing conditions, and requested traceability information. EU due-diligence rules require evidence of legality and deforestation-free production; the rules themselves do not demonstrate achieved environmental outcomes. [T1:4] [T1:W23] [T1:W24]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and workers; distant consumers**",
        "description": "Make production, livelihood, and purchasing decisions."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Estates, commodity traders, refiners, manufacturers, and retailers**",
        "description": "Connect farms with distant markets and determine sourcing practices."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian authorities and importing-country policymakers**",
        "description": "Establish production, trade, energy, and environmental requirements."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, certification bodies, NGOs, and producer organizations**",
        "description": "Develop standards, assess compliance, communicate impacts, and support or represent producers."
      }
    ],
    "causes": {
      "economic": [
        "Distant food, cosmetics, industrial, and energy demand creates markets for Indonesian production. Commodity prices transmit these incentives to producers, although price–deforestation associations alone do not identify individual importing countries’ causal contributions. [T1:4] [T1:W4]"
      ],
      "political / institutional": [
        "Historical EU and US bioenergy policies encouraged demand, while environmental market-access requirements influence acceptable sourcing practices.",
        "Indonesia’s export taxation and domestic biodiesel policies influence the relationship between export and domestic markets. [T1:4] [T1:W21] [T1:W24]"
      ],
      "technological / infrastructural": [
        "Processing networks and traceability capacity shape access to distant markets. Interview evidence describes early refinery segregation responses and barriers involving land documentation and geolocation; it does not establish postimplementation EUDR impacts. [T1:W23]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Export sales generate revenue, but aggregate earnings do not establish net benefits for every household or community. [T1:W2] [T1:W3]",
        "**Importing systems:** Businesses and consumers obtain edible oil and industrial inputs; net price and welfare effects remain unquantified.",
        "**Pakistan—candidate spillover role:** Changes in Indonesia–EU trade could alter purchasing conditions. Neither direction nor magnitude is established."
      ],
      "ecological / biological": [
        "**Indonesia:** Export-linked production carries forest-conversion and fragmentation burdens. [T1:1]",
        "**Certified Indonesian concessions:** Historical evaluation estimated a 33% relative reduction in deforestation associated with RSPO certification, but found no causal effect on peatland forest loss or active-fire detections. Certification was therefore not equivalent to zero environmental damage. [T1:W18]"
      ],
      "cultural / social / demographic": [
        "**Indonesian producing communities:** Global trade can coexist with income gains, dispossession, and labor abuses. The supplied evidence documents both benefits and serious harms in different populations and locations. [T1:W3] [T1:W15] [T1:W16]",
        "**Smallholders supplying regulated markets:** Documentation and traceability requirements may create participation costs; the supplied EUDR report discusses anticipated risks and early responses, not proven sector-wide exclusion. [T1:W23]"
      ],
      "hydrological": [
        "**Indonesian sourcing landscapes:** Nitrogen-related pollution footprints and localized seasonal water pressures are associated with production embodied in exports. Importing the product does not relocate these physical impacts to the importing watershed. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia and the global climate:** Land conversion, peat-related emissions, and mill-effluent methane can undermine claimed climate benefits of palm-based fuels. Life-cycle results depend on land-use history and treatment practices rather than the renewable label alone. [T1:W7] [T1:W8]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Demand from India through pericoupling and from distant markets through telecoupling can reinforce production incentives within Indonesia. Domestic biodiesel demand adds another source of demand, meaning reduced exports to one destination need not produce a proportional reduction in production or land pressure. Establishing the relative contributions requires joint analysis of domestic consumption, trade, prices, and land-use change. [T1:4] [T1:W4] [T1:W21]",
    "**Feedback loops:** Better agronomy can raise smallholder yields and profits, but greater profitability can also encourage plantation expansion. Field evidence supports productivity and profit gains, while modeling shows that market responses can substantially weaken expected land savings. Yield improvement therefore needs evaluation alongside spatial planning and enforcement, rather than being treated as automatic forest protection. [T1:W12] [T1:W13]",
    "**Spillover effects:** International certification can change clearing within certified supply bases while also affecting surrounding or otherwise connected land. The supplied review reports spatially heterogeneous positive and negative effects in Kalimantan that offset one another, producing an insignificant net regional effect in that analysis. At Indonesia’s national resolution, these neighboring-land effects occur within the focal system; they are not evidence of a separate country-level spillover system. [T1:5]"
  ],
  "research_gaps": [
    "**Clarify the research scope.** Which years, provinces, and outcomes are priorities—forest conservation, greenhouse gases, water, poverty, labor rights, Indigenous rights, or a defined combination? Distinguish national performance from outcomes for particular communities.",
    "**Trace product-specific supply chains.** Link farms, mills, refineries, ports, and destinations, separating crude palm oil, refined products, and biofuel feedstocks. This would allow environmental and social impacts to be allocated to domestic, pericoupled, and telecoupled demand without treating national trade totals as bilateral evidence.",
    "**Identify causes rather than only associations.** Analyze foreign demand, domestic biodiesel policy, prices, tenure, and enforcement together. Include delays between clearing and planting: substantial areas of cleared land remain idle, complicating attribution based on immediate land conversion. [T1:W5]",
    "**Measure distributional outcomes.** Compare independent smallholders, company-linked growers, workers, women, Indigenous communities, and firms. Certification outcomes vary with communities’ prior livelihood systems, so averages may conceal losses among initially subsistence-oriented communities. [T1:W19]",
    "**Verify spillover pathways and additional neighboring connections.** Test the proposed Pakistan price/sourcing pathway using trade and price data. Investigate actual investment, commodity, and pollution flows involving Malaysia and other neighbors; shared production importance or adjacency does not establish a coupling. For haze, distinguish palm-related contributions from other fire sources—Indonesia’s 2015 fire losses cannot all be attributed to palm oil. [T1:W9]",
    "**Evaluate flow-based governance.** Connect Indonesian land, labor, and environmental enforcement with buyer accountability, traceability, and smallholder support. Assess whether ISPO, RSPO, and importing-market requirements improve ecological and welfare outcomes—not simply whether certificates or digital records exist. [T1:W18] [T1:W22] [T1:W23]"
  ],
  "evidence_coverage_note": "**Strong evidence base:** Official production and trade statistics support the sector’s scale and the Indonesia–India connection. Multiple studies document Indonesian forest conversion and fragmentation, although their time periods and land-cover definitions differ and their estimates are not interchangeable. [T1:W2] [T1:1] [T1:W4] [T1:W5]\n\n**Substantial but differentiated social evidence:** District and household studies support livelihood benefits in some settings, while NGO investigations document serious rights and labor problems in specific operations and communities. Neither evidence stream supports a uniform national sustainability verdict. Certification research likewise finds heterogeneous outcomes. [T1:W3] [T1:W14] [T1:W15] [T1:W16] [T1:W19]\n\n**Limited evidence:** Bilateral sourcing, importer-country environmental effects, and geographically specific international spillovers remain thin. Pakistan’s proposed spillover role is unverified. The broad regional and trade-reallocation summaries do not independently establish particular Malaysia–Indonesia flows or quantify policy-induced diversion. The domestic-demand exposure percentage comes from one supplied Trase summary and is not an annual clearing or causal-attribution estimate. [T1:7] [T1:8] [T1:W1]\n\n**Inferred rather than directly measured:** Commercial return payments and possible importer land–water responses are analytical mechanisms, not quantified findings here. Similarly, legal requirements establish governance arrangements, not compliance or sustainability achievements; modeled hydrological and intensification outcomes must remain distinguished from observations. [T1:W10] [T1:W13] [T1:W22] [T1:W24]",
  "raw_text": "## 1. Coupling Classification\n\n**Indonesia’s palm oil sector involves all three coupling types.** Sustainability cannot be assessed from export earnings or plantation yields alone: the analysis must connect economic benefits with environmental impacts, distributional outcomes, and governance.\n\nI use **Indonesia as the national focal system**. Interactions within Indonesia—including between provinces—are therefore intracoupling at this resolution. Study years, provincial priorities, and sustainability indicators remain to be clarified.\n\n- **Intracoupling:** Plantation establishment, farming, milling, domestic consumption, employment, land governance, and ecosystem change connect human and natural subsystems within Indonesia.\n- **Pericoupling:** Indonesia exports palm oil to **India**, which the supplied adjacency database classifies as a maritime neighbor. Actual exports independently establish the connection; adjacency alone would not suffice. Under this boundary convention, Indonesia–India trade is pericoupling, despite its long shipping routes. [T1:W2]\n- **Telecoupling:** Exports connect Indonesia with nonadjacent importing systems, including **China, Pakistan, the European Union, and the United States**. Switzerland provides a smaller, specifically documented example. Payments and regulatory information connect these systems in the reverse direction. [T1:4] [T1:W21]\n\nThe principal category from Liu et al.’s (2013) list is **trade**. Certification and regulatory information accompany that trade; commercial payments should not automatically be classified as development investment or conservation investment.\n\n**Quantitative baseline:** BPS reports 47.08 million tonnes of Indonesian crude palm oil production in 2023, alongside 27.54 million tonnes of palm oil exports worth US$24.01 billion. These statistics cover different product groupings and should not be treated as a simple production–export balance. [T1:W2]\n\n## 2. Intracoupling Analysis — Within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia’s palm oil production, processing, consumption, and governance system**\n\n- **Human subsystem:** Independent and company-linked smallholders; plantation workers; Indigenous and other local communities; private and state estates; mills, refiners, food and biodiesel businesses; national and subnational governments; certification bodies and civil society.\n- **Natural subsystem:** Oil palm agroecosystems, remaining tropical forests, peatlands, biodiversity, soils, rivers, groundwater, and plantation-associated habitats.\n- **Geographic scope:** Indonesia nationally, with production concentrated in Sumatra and Kalimantan and additional development elsewhere. Smallholders managed 42.29% of recorded plantation area in 2023, making their circumstances central rather than peripheral to sustainability analysis. [T1:2] [T1:W2]\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Plantations → Indonesian mills → refineries, domestic users, and export ports.\n- **Description:** Fresh fruit bunches, crude palm oil, and processed products. Only the movement before crossing Indonesia’s boundary is intracoupling; subsequent exports belong in the relevant external coupling section.\n\n**Matter Flow**\n- **Direction:** Fertilized fields and mill-effluent systems → Indonesian soils and waterways.\n- **Description:** Nutrients, sediment, and organic wastes. Their magnitude depends on land cover, fertilizer practices, riparian protection, and wastewater treatment. [T1:W7] [T1:W10]\n\n**Capital Flow**\n- **Direction:** Indonesian processors and buyers → growers, workers, and service providers; levy-funded institutions → biodiesel support and smallholder replanting.\n- **Description:** Crop payments, wages, domestic purchases, subsidies, and reinvestment. Export receipts can subsequently support these internal flows, but their distribution must be measured rather than assumed. Export levies finance biodiesel subsidies and replanting, among other activities. [T1:W21]\n\n**Energy Flow**\n- **Direction:** Indonesian palm-based biodiesel producers → domestic fuel distribution and transport.\n- **Description:** Energy supplied through palm-based biodiesel. Indonesia increased its biodiesel blend requirement to 40% in January 2025, according to the OECD’s 2025 review. [T1:W21]\n\n**Information Flow**\n- **Direction:** Indonesian regulators, researchers, certification implementers, and firms ↔ growers and mills.\n- **Description:** Agronomic recommendations, land documentation, monitoring information, certification requirements, and traceability data. The 2025 ISPO regulation establishes expanded certification coverage and information-sharing arrangements; actual implementation requires separate assessment. [T1:W12] [T1:W22]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders, workers, and local communities:** Make cultivation, labor, investment, and livelihood decisions and negotiate—or contest—access to land.\n- [Firms / traders / corporations] **Estates, mills, refiners, and biodiesel companies:** Determine sourcing, processing, employment conditions, and investment.\n- [Governments / policymakers] **National and subnational authorities:** Regulate land allocation, labor, environmental protection, certification, and levy expenditure.\n- [Organizations / NGOs] **Farmer organizations, certification bodies, NGOs, and research institutions:** Support training, monitoring, representation, research, and accountability.\n- [Non-human agents] **Oil palms:** Their biological responses to nutrients and management actively mediate productivity and input requirements; this role is more specific than simply identifying the crop as a resource. [T1:W12]\n\n### 2.4 Causes\n\n**Economic**\n- Expected returns, agricultural employment, household livelihood needs, and domestic demand encourage cultivation and processing. Historical plantation expansion and forest loss were associated with palm oil prices. [T1:W3] [T1:W4]\n\n**Political / Institutional**\n- Biodiesel mandates, export-levy financing, land-allocation arrangements, and certification requirements shape production incentives.\n- Weak tenure protection and inadequate consultation have contributed to dispossession in documented community cases. [T1:W15] [T1:W21] [T1:W22]\n\n**Technological / Infrastructural**\n- Milling and refining capacity enable production to reach markets. Agronomic practices and wastewater-treatment technologies influence output, profits, and emissions. [T1:2] [T1:W7] [T1:W12]\n\n**Hydrological**\n- Water availability and drainage influence plantation management. Where irrigation occurs, dry-season withdrawals can increase local scarcity; peat drainage also changes water conditions and emissions. [T1:1] [T1:W7]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia—producing districts and households:** Historical research finds faster poverty reduction, higher agricultural labor returns, and increased local public revenues associated with expansion. These benefits are not equivalent to a comprehensive net-welfare assessment. [T1:W3]\n- **Participating smallholders:** Improved agronomy increased profits by approximately 20% in a four-year field comparison; this finding should not be generalized to every producer. [T1:W12]\n\n**Ecological / Biological**\n- **Indonesia—forest and plantation landscapes:** Oil palm expansion has caused forest conversion and fragmentation. One national reconstruction found that 3.09 million hectares of forest lost during 2001–2019 ultimately became oil palm plantations. [T1:1] [T1:W4]\n- **Managed plantations:** Tree-island enrichment improved biodiversity and ecosystem functioning in a Sumatran experiment without reducing landscape-scale oil palm yield. It does not substitute for protecting remaining forests. [T1:W11]\n- **National demand attribution:** The supplied Trase summary attributes 67% of assessed 2024 deforestation exposure to domestic demand. This is a lagged exposure indicator—not a statement that domestic demand caused 67% of new clearing in 2024. [T1:W1]\n\n**Cultural / Social / Demographic**\n- **Some smallholder households:** Oil palm income has supported nutrition and education expenditure. [T1:W14]\n- **Investigated Indigenous communities and plantation workers:** Documented cases include customary-land loss, cultural disruption, hazardous work, child labor, and gender inequalities. These investigations establish serious case-specific problems, not national prevalence rates. [T1:W15] [T1:W16]\n\n**Hydrological**\n- **Kais River watershed:** A modeling study estimated 21% higher surface runoff and approximately 144% higher total phosphorus following plantation establishment. These are watershed-specific modeled changes, not nationwide measurements. [T1:W10]\n\n**Climatic / Atmospheric**\n- **Indonesia—plantations and mills:** Forest conversion, peat-related processes, and mill effluent generate greenhouse gases. Measurements confirm methane emissions from some Indonesian mills. [T1:W7] [T1:W8]\n- **Biodiesel production:** Climate performance depends strongly on previous land use and management. The assessed first-rotation, forest-conversion pathway exceeded fossil-diesel emissions; more favorable second-rotation and degraded-land results were modeled scenarios. [T1:W7]\n\n## 3. Pericoupling Analysis — Adjacent Systems\n\n### 3.1 Systems Identification\n\nThe clearest independently supported neighboring-country connection in the supplied evidence is **Indonesia–India trade**. Other neighboring countries should not be added merely because they are adjacent or major palm oil producers.\n\n**Sending System (adjacent): Indonesia—palm oil**\n**Receiving System (adjacent): Indonesia—commercial payments**\n\n- **Human subsystem:** Growers, workers, mills, exporters, and authorities governing production and export taxation.\n- **Natural subsystem:** Plantation landscapes, forests, peatlands, soils, and watersheds supplying exported production.\n- **Geographic scope:** Indonesia; the specific Indian-market sourcing areas remain unidentified.\n\n**Receiving System (adjacent): India—palm oil**\n**Sending System (adjacent): India—commercial payments**\n\n- **Human subsystem:** Palm oil importers, processors, industrial users, consumers, and trade authorities.\n- **Natural subsystem:** Domestic agricultural land, soils, and water resources potentially affected by imported-versus-domestically-produced vegetable oil choices. Such environmental responses are not measured in the supplied evidence.\n- **Geographic scope:** India nationally.\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India.\n- **Description:** Palm oil products. BPS reports that India received **86.71% of Indonesia’s crude palm oil export volume in 2023**—not 86.71% of all palm oil products or Indonesian production. [T1:W2]\n- **Embodied attributes:** Production-related water use, pollution footprints, and emissions can be allocated to this trade. These are accounting attributes; they are not additional shipments of water or CO₂. [T1:1]\n\n**Capital Flow**\n- **Direction:** Indian buyers → Indonesian exporters.\n- **Description:** Commercial payments corresponding to the recorded trade. The supplied passages do not provide a bilateral payment total or establish how much ultimately reaches growers and workers.\n\n### 3.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers; Indian consumers:** Participate in production and final demand.\n- [Firms / traders / corporations] **Indonesian exporters and Indian importers/processors:** Arrange purchases, prices, sourcing, and logistics.\n- [Governments / policymakers] **Indonesian and Indian trade authorities:** Govern market access and trade conditions; specific Indian policy effects require additional evidence.\n\n### 3.4 Causes\n\n**Economic**\n- Indian dietary and industrial demand connects Indonesian production with neighboring-country consumption. [T1:4]\n\n**Political / Institutional**\n- Indonesia’s export taxes and levies influence producer prices and the allocation of revenue between exporting and domestic uses. [T1:W21]\n\n**Technological / Infrastructural**\n- Mills, refineries, and freight systems make the exchange possible. The supplied evidence establishes processing capacity but does not identify India-specific shipping routes or sourcing networks. [T1:2]\n\n### 3.5 Effects\n\n**Economic**\n- **Indonesia:** Export receipts support commercial activity, although India-specific effects on employment, household income, and fiscal revenue are not isolated.\n- **India:** Imports supply vegetable oil and industrial inputs. Consumer-price and welfare effects require an explicit counterfactual.\n\n**Ecological / Biological**\n- **Indonesia:** Production serving Indian demand can carry forest-conversion and fragmentation burdens. Their magnitude cannot be assigned from export shares alone: farm-level sourcing and land-use histories are needed. [T1:1]\n- **India:** Whether imports reduce domestic agricultural expansion or instead change consumption and substitution patterns remains unresolved.\n\n**Hydrological**\n- **Indonesian sourcing watersheds:** Fertilizer-related pollution and, where applicable, seasonal water stress remain in producing landscapes while their footprints can be associated with consumption in India. No India-specific footprint is quantified here. [T1:1]\n\n## 4. Telecoupling Analysis — Distant Systems\n\n### 4.1 Systems Identification\n\nRoles are **flow-specific**: Indonesia sends oil and receives payments; importing systems have the reverse roles. The examples below come from different source years and are not a current market-share ranking. Importers’ natural-subsystem descriptions identify resources to investigate, not demonstrated environmental changes.\n\n**Sending System (distant): Indonesia—palm oil**\n**Receiving System (distant): Indonesia—payments and external requirements**\n\n- **Human subsystem:** Export-oriented growers, plantation workers, estates, mills, refiners, traders, and regulators.\n- **Natural subsystem:** Export-supplying agroecosystems, forests, peatlands, soils, and watersheds.\n- **Geographic scope:** Indonesia, particularly producing landscapes in Sumatra and Kalimantan. [T1:1] [T1:2]\n\n**Receiving System (distant): China—palm oil**\n**Sending System (distant): China—purchase payments and demand information**\n\n- **Human subsystem:** Importers, processors, industrial users, and consumers; China is specifically identified as a destination for processed Indonesian palm oil.\n- **Natural subsystem:** Agricultural land, soils, and freshwater resources potentially affected by vegetable-oil sourcing and substitution.\n- **Geographic scope:** China nationally. [T1:2]\n\n**Receiving System (distant): European Union—palm oil products**\n**Sending System (distant): European Union—payments and regulatory information**\n\n- **Human subsystem:** Food, cosmetics, and biofuel businesses; consumers; certification organizations; EU and member-state regulators.\n- **Natural subsystem:** Agricultural ecosystems, soils, and water resources relevant to alternative oil production, alongside environmental consequences of fuel choices.\n- **Geographic scope:** EU member states, excluding Switzerland. [T1:4] [T1:W24]\n\n**Receiving System (distant): Pakistan—palm oil**\n**Sending System (distant): Pakistan—purchase payments**\n\n- **Human subsystem:** Importers, refiners, industrial users, and consumers.\n- **Natural subsystem:** Domestic agricultural land, soils, and water resources potentially affected by imported oil availability.\n- **Geographic scope:** Pakistan nationally. Its receiving role is documented, but environmental effects within Pakistan are not quantified. [T1:4]\n\n**Receiving System (distant): United States—palm oil products**\n**Sending System (distant): United States—payments and policy information**\n\n- **Human subsystem:** Importers, food and cosmetic industries, biofuel-related businesses, consumers, and policymakers.\n- **Natural subsystem:** Agricultural ecosystems, soils, and freshwater resources potentially implicated in vegetable-oil substitution.\n- **Geographic scope:** United States; the supplied literature describes its historical receiving and bioenergy-policy roles. [T1:4]\n\n**Receiving System (distant): Switzerland—palm oil**\n**Sending System (distant): Switzerland—payments and market-access requirements**\n\n- **Human subsystem:** Importers, certification organizations, consumers, and trade authorities.\n- **Natural subsystem:** Agricultural land, soils, and water resources relevant to alternative sourcing choices; impacts are unmeasured here.\n- **Geographic scope:** Switzerland. The documented preferential arrangement admitted 21 tonnes in 2022; this is not a measure of all Swiss palm oil imports. [T1:W21]\n\n**Spillover System: Pakistan—candidate role relative to changes in Indonesia–EU trade**\n\n- **Human subsystem:** Pakistani importers, refiners, consumers, and domestic oilseed producers could be indirectly affected by changes in international availability, sourcing, or prices.\n- **Natural subsystem:** Domestic oilseed-growing land, soils, and water resources could respond if altered import conditions change local cultivation.\n- **Geographic scope:** Pakistan nationally.\n- **Evidence status:** Pakistan’s direct-import role is established. Its additional spillover role is a **hypothesis**, motivated by the supplied discussion of displaced buyers and trade reallocation—not a demonstrated Pakistan-specific consequence of EU policy. [T1:4] [T1:8]\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, EU, United States, and Switzerland.\n- **Description:** Crude or processed palm oil and relevant derived products; product composition differs among destinations. China’s processed-oil connection and Switzerland’s limited preferential imports have specific support. [T1:2] [T1:4] [T1:W21]\n- **Embodied attributes:** Virtual water use, carbon footprints, and grey water footprints connect consumption with Indonesian production pressures. A grey water footprint is a pollution-assimilation indicator, not a physical volume of wastewater exported abroad. [T1:1]\n\n**Capital Flow**\n- **Direction:** Distant importing businesses → Indonesian exporters.\n- **Description:** Purchase payments. National export revenue includes pericoupled trade with India, so it must not be presented as a telecoupling-only total. Bilateral values and domestic revenue distribution require additional data. [T1:W2]\n\n**Energy Flow**\n- **Direction:** Indonesian palm-based feedstocks → importing biofuel systems.\n- **Description:** Chemical energy carried in palm-based feedstocks. The literature identifies foreign bioenergy demand, but not every palm oil shipment is an energy flow in its final use. [T1:4]\n\n**Information Flow**\n- **Direction:** Foreign policymakers, buyers, and certification bodies → Indonesian firms and producers; producers and suppliers → buyers.\n- **Description:** Renewable-energy policy signals, sustainability requirements, sourcing conditions, and requested traceability information. EU due-diligence rules require evidence of legality and deforestation-free production; the rules themselves do not demonstrate achieved environmental outcomes. [T1:4] [T1:W23] [T1:W24]\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers; distant consumers:** Make production, livelihood, and purchasing decisions.\n- [Firms / traders / corporations] **Estates, commodity traders, refiners, manufacturers, and retailers:** Connect farms with distant markets and determine sourcing practices.\n- [Governments / policymakers] **Indonesian authorities and importing-country policymakers:** Establish production, trade, energy, and environmental requirements.\n- [Organizations / NGOs] **RSPO, certification bodies, NGOs, and producer organizations:** Develop standards, assess compliance, communicate impacts, and support or represent producers.\n\n### 4.4 Causes\n\n**Economic**\n- Distant food, cosmetics, industrial, and energy demand creates markets for Indonesian production. Commodity prices transmit these incentives to producers, although price–deforestation associations alone do not identify individual importing countries’ causal contributions. [T1:4] [T1:W4]\n\n**Political / Institutional**\n- Historical EU and US bioenergy policies encouraged demand, while environmental market-access requirements influence acceptable sourcing practices.\n- Indonesia’s export taxation and domestic biodiesel policies influence the relationship between export and domestic markets. [T1:4] [T1:W21] [T1:W24]\n\n**Technological / Infrastructural**\n- Processing networks and traceability capacity shape access to distant markets. Interview evidence describes early refinery segregation responses and barriers involving land documentation and geolocation; it does not establish postimplementation EUDR impacts. [T1:W23]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia:** Export sales generate revenue, but aggregate earnings do not establish net benefits for every household or community. [T1:W2] [T1:W3]\n- **Importing systems:** Businesses and consumers obtain edible oil and industrial inputs; net price and welfare effects remain unquantified.\n- **Pakistan—candidate spillover role:** Changes in Indonesia–EU trade could alter purchasing conditions. Neither direction nor magnitude is established.\n\n**Ecological / Biological**\n- **Indonesia:** Export-linked production carries forest-conversion and fragmentation burdens. [T1:1]\n- **Certified Indonesian concessions:** Historical evaluation estimated a 33% relative reduction in deforestation associated with RSPO certification, but found no causal effect on peatland forest loss or active-fire detections. Certification was therefore not equivalent to zero environmental damage. [T1:W18]\n\n**Cultural / Social / Demographic**\n- **Indonesian producing communities:** Global trade can coexist with income gains, dispossession, and labor abuses. The supplied evidence documents both benefits and serious harms in different populations and locations. [T1:W3] [T1:W15] [T1:W16]\n- **Smallholders supplying regulated markets:** Documentation and traceability requirements may create participation costs; the supplied EUDR report discusses anticipated risks and early responses, not proven sector-wide exclusion. [T1:W23]\n\n**Hydrological**\n- **Indonesian sourcing landscapes:** Nitrogen-related pollution footprints and localized seasonal water pressures are associated with production embodied in exports. Importing the product does not relocate these physical impacts to the importing watershed. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia and the global climate:** Land conversion, peat-related emissions, and mill-effluent methane can undermine claimed climate benefits of palm-based fuels. Life-cycle results depend on land-use history and treatment practices rather than the renewable label alone. [T1:W7] [T1:W8]\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Demand from India through pericoupling and from distant markets through telecoupling can reinforce production incentives within Indonesia. Domestic biodiesel demand adds another source of demand, meaning reduced exports to one destination need not produce a proportional reduction in production or land pressure. Establishing the relative contributions requires joint analysis of domestic consumption, trade, prices, and land-use change. [T1:4] [T1:W4] [T1:W21]\n\n- **Feedback loops:** Better agronomy can raise smallholder yields and profits, but greater profitability can also encourage plantation expansion. Field evidence supports productivity and profit gains, while modeling shows that market responses can substantially weaken expected land savings. Yield improvement therefore needs evaluation alongside spatial planning and enforcement, rather than being treated as automatic forest protection. [T1:W12] [T1:W13]\n\n- **Spillover effects:** International certification can change clearing within certified supply bases while also affecting surrounding or otherwise connected land. The supplied review reports spatially heterogeneous positive and negative effects in Kalimantan that offset one another, producing an insignificant net regional effect in that analysis. At Indonesia’s national resolution, these neighboring-land effects occur within the focal system; they are not evidence of a separate country-level spillover system. [T1:5]\n\n## 6. Research Gaps and Suggestions\n\n1. **Clarify the research scope.** Which years, provinces, and outcomes are priorities—forest conservation, greenhouse gases, water, poverty, labor rights, Indigenous rights, or a defined combination? Distinguish national performance from outcomes for particular communities.\n\n2. **Trace product-specific supply chains.** Link farms, mills, refineries, ports, and destinations, separating crude palm oil, refined products, and biofuel feedstocks. This would allow environmental and social impacts to be allocated to domestic, pericoupled, and telecoupled demand without treating national trade totals as bilateral evidence.\n\n3. **Identify causes rather than only associations.** Analyze foreign demand, domestic biodiesel policy, prices, tenure, and enforcement together. Include delays between clearing and planting: substantial areas of cleared land remain idle, complicating attribution based on immediate land conversion. [T1:W5]\n\n4. **Measure distributional outcomes.** Compare independent smallholders, company-linked growers, workers, women, Indigenous communities, and firms. Certification outcomes vary with communities’ prior livelihood systems, so averages may conceal losses among initially subsistence-oriented communities. [T1:W19]\n\n5. **Verify spillover pathways and additional neighboring connections.** Test the proposed Pakistan price/sourcing pathway using trade and price data. Investigate actual investment, commodity, and pollution flows involving Malaysia and other neighbors; shared production importance or adjacency does not establish a coupling. For haze, distinguish palm-related contributions from other fire sources—Indonesia’s 2015 fire losses cannot all be attributed to palm oil. [T1:W9]\n\n6. **Evaluate flow-based governance.** Connect Indonesian land, labor, and environmental enforcement with buyer accountability, traceability, and smallholder support. Assess whether ISPO, RSPO, and importing-market requirements improve ecological and welfare outcomes—not simply whether certificates or digital records exist. [T1:W18] [T1:W22] [T1:W23]\n\n## 7. Evidence Coverage\n\n**Strong evidence base:** Official production and trade statistics support the sector’s scale and the Indonesia–India connection. Multiple studies document Indonesian forest conversion and fragmentation, although their time periods and land-cover definitions differ and their estimates are not interchangeable. [T1:W2] [T1:1] [T1:W4] [T1:W5]\n\n**Substantial but differentiated social evidence:** District and household studies support livelihood benefits in some settings, while NGO investigations document serious rights and labor problems in specific operations and communities. Neither evidence stream supports a uniform national sustainability verdict. Certification research likewise finds heterogeneous outcomes. [T1:W3] [T1:W14] [T1:W15] [T1:W16] [T1:W19]\n\n**Limited evidence:** Bilateral sourcing, importer-country environmental effects, and geographically specific international spillovers remain thin. Pakistan’s proposed spillover role is unverified. The broad regional and trade-reallocation summaries do not independently establish particular Malaysia–Indonesia flows or quantify policy-induced diversion. The domestic-demand exposure percentage comes from one supplied Trase summary and is not an annual clearing or causal-attribution estimate. [T1:7] [T1:8] [T1:W1]\n\n**Inferred rather than directly measured:** Commercial return payments and possible importer land–water responses are analytical mechanisms, not quantified findings here. Similarly, legal requirements establish governance arrangements, not compliance or sustainability achievements; modeled hydrological and intensification outcomes must remain distinguished from observations. [T1:W10] [T1:W13] [T1:W22] [T1:W24]",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Switzerland (CHE): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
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
        "target": "CHN",
        "direction": "Indonesia → China",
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
        "target": "PAK",
        "direction": "Indonesia → Pakistan",
        "bidirectional": false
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
        "source": "CHN",
        "target": "IDN",
        "direction": "China → Indonesia",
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
        "source": "PAK",
        "target": "IDN",
        "direction": "Pakistan → Indonesia",
        "bidirectional": false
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
        "category": "energy",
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
        "category": "energy",
        "source": "IDN",
        "target": "USA",
        "direction": "Indonesia → United States",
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
