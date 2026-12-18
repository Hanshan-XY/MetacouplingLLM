# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "This is a **national-scale scoping analysis**, with Indonesia treated as the focal coupled human and natural system (CHANS). Because your description does not specify a study period or particular production regions, the findings below retain their source-specific dates and distinguish documented impacts from mechanisms requiring further testing.\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, employment, land governance, and interactions with forests, peatlands, biodiversity, and water occur within Indonesia. These within-country interactions are essential for understanding sustainability—not all production pressure can be attributed to exports.\n- **Pericoupling:** Indonesia exports palm oil to **India**, which is adjacent to Indonesia under the supplied maritime-boundary definition. The trade is independently documented, so this classification rests on an actual flow, not adjacency alone. [T1:4] [T1:W2]\n- **Telecoupling:** Palm oil exports connect Indonesia with distant consumption systems, including **China, Pakistan, the European Union, and—in the historical literature—the United States**. Commodity flows are accompanied by financial exchanges, regulatory information, and environmental footprints attributed to consumption. [T1:2] [T1:4]\n\n**Boundary distinction:** Although a supplied passage labels India a telecoupled receiver, the maritime-adjacency convention used here places Indonesia–India trade under **pericoupling**. It should not also be counted as telecoupling at this same national scale.\n\nThe principal relevant telecoupling category from Liu et al. (2013) is **trade**. Foreign investment is an additional process to investigate, but ownership links alone do not establish the timing or magnitude of investment flows.",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia",
        "human_subsystem": "Independent and company-linked smallholders; private and state-owned plantation enterprises; workers; mills and refineries; domestic food and biodiesel industries; consumers; national and subnational governments; and forest-dependent communities.",
        "natural_subsystem": "Oil palm agroecosystems, tropical forests, peatlands, mineral soils, rivers, groundwater, and associated biodiversity.",
        "geographic_scope": "Indonesia’s national territory. The literature identifies Sumatra and Kalimantan as major production regions; Papua is also important when considering remaining forests and potential expansion. [T1:2] [T1:W18]",
        "description": "At this boundary, even long-distance shipments between Indonesian islands are **intracoupling**. A province-level study could classify those same movements differently."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Plantations → Indonesian mills and refineries → domestic food and industrial users.",
        "description": "Fresh fruit bunches, crude palm oil, and refined products. The supplied evidence documents substantial processing-capacity expansion and domestic consumption, but does not provide a complete internal shipment network. [T1:2] [T1:W2]"
      },
      {
        "category": "matter",
        "direction": "Fertilizer applications → plantation soils and palms → groundwater and streams.",
        "description": "Nutrient uptake and losses, including nitrogen, phosphorus, and potassium. Their magnitude depends on fertilizer practices, soil texture, rainfall, and hydrological conditions. [T1:W10]"
      },
      {
        "category": "capital",
        "direction": "Indonesian mills, processors, and firms → growers, workers, suppliers, and domestic investment.",
        "description": "Crop payments, wages, operating expenditure, and potential reinvestment. These are relevant transaction pathways, but their aggregate magnitudes and distribution are not supplied."
      },
      {
        "category": "energy",
        "direction": "Indonesian palm-based fuel production → domestic fuel distribution and users.",
        "description": "Chemical energy carried by palm-based biodiesel. Domestic biofuel demand interacts with the availability of oil for food and exports; forecast blending assumptions should not be treated as observed consumption. [T1:8] [T1:W1]"
      },
      {
        "category": "information",
        "direction": "Regulators, researchers, certification bodies, and farmer organizations ↔ producers and processors.",
        "description": "Agricultural advice, environmental monitoring, certification requirements, and traceability information. Indonesia’s revised ISPO framework establishes obligations and assistance provisions, but does not itself demonstrate implementation or uptake. [T1:W22]"
      },
      {
        "category": "people",
        "direction": "Plantation communities and households ↔ plantations and processing workplaces.",
        "description": "Labour movement and employment within Indonesia. The evidence documents plantation working conditions, but does not establish a national migration matrix. [T1:W15] [T1:W16]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders, workers, and local residents**",
        "description": "Make production and livelihood decisions, supply labour, and experience changes in income, land access, health, and environmental conditions. [T1:W13] [T1:W14]"
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, mills, refiners, and domestic buyers**",
        "description": "Determine sourcing, investment, management practices, processing, and employment conditions."
      },
      {
        "level": "governments / policymakers",
        "name": "**National, provincial, and district authorities**",
        "description": "Regulate land allocation, environmental protection, labour conditions, certification, and domestic fuel demand. [T1:W22]"
      },
      {
        "level": "organizations / NGOs",
        "name": "**Farmer cooperatives, unions, researchers, certification organizations, and civil society**",
        "description": "Support collective action, generate evidence, monitor practices, and influence accountability. [T1:W16] [T1:W22]"
      },
      {
        "level": "non-human agents",
        "name": "**Oil palms and associated vegetation**",
        "description": "Biological processes—including age-dependent productivity and nutrient uptake—mediate production and environmental outcomes. Harvested palm oil is a **flow**, rather than an agent. [T1:W10] [T1:W11]"
      }
    ],
    "causes": {
      "economic": [
        "Demand for agricultural income, employment, domestic food products, and fuel encourages production.",
        "Prices influence expansion incentives: historical analysis found associations between lower palm oil prices, reduced industrial plantation development, and lower forest loss. [T1:W3]"
      ],
      "political / institutional": [
        "Land allocation, licensing, tenure arrangements, and enforcement shape where and how plantations develop.",
        "ISPO certification requirements influence management and documentation obligations; legal requirements should be distinguished from verified compliance. [T1:W18] [T1:W22]"
      ],
      "technological / infrastructural": [
        "Milling, refining, transport, and market access facilitate production and commercialization.",
        "Replanting and improved planting material affect future production from existing plantation areas. [T1:2] [T1:W11]"
      ],
      "ecological / biological": [
        "Palm age, nutrient requirements, vegetation management, and ecosystem functions affect yields and input requirements. [T1:W9] [T1:W10] [T1:W11]"
      ],
      "hydrological": [
        "Seasonal water availability and differences in soils and groundwater pathways influence production constraints and nutrient transport. These conditions vary between landscapes. [T1:1] [T1:W10]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Historical expansion increased agricultural labour returns, household spending, and local public revenues in a district-level study covering 2002–2015. These findings do not imply that every household benefited equally. [T1:W12]",
        "**Indonesia:** Financing constraints and ageing plantations create different risks for different smallholder groups. [T1:W14]"
      ],
      "ecological / biological": [
        "**Indonesia:** Forest conversion and fragmentation reduce habitat and threaten forest-dependent species. Approximately 3.09 million hectares of primary forest lost during 2001–2019 were ultimately converted to oil palm; this is not equivalent to all Indonesian forest loss being caused by palm oil. [T1:W3] [T1:W7]",
        "**Indonesia:** Existing plantations offer opportunities for ecological improvement. A Jambi tree-island experiment increased biodiversity and ecosystem functioning without reducing yield at the overall plantation-landscape scale, but cannot substitute for conserving natural forests. [T1:W8]",
        "**Indonesia:** Domestic consumption is consequential: the supplied Trase analysis attributed 67% of assessed **multi-year deforestation exposure** to domestic demand. This is not a share of forest cleared in a single year. [T1:W2]"
      ],
      "cultural / social / demographic": [
        "**Indonesia:** Welfare outcomes vary with prior livelihoods, market integration, and forest dependence. Remote, forested subsistence-oriented villages experienced less favourable outcomes than more market-oriented villages in the Kalimantan study. [T1:W13]",
        "**Indonesia:** Investigations at specified plantations document labour abuses, gender inequalities, land-access losses, and inadequate consultation. These findings are serious but are not nationally representative prevalence estimates. [T1:W15] [T1:W17]"
      ],
      "hydrological": [
        "**Indonesia:** Fertilizer use creates potential nutrient-pollution pressures and water-footprint burdens. However, one mature-plantation study in Riau found low stream nutrient concentrations and no eutrophication under its observed conditions. Pollution should therefore be measured rather than assumed uniformly. [T1:1] [T1:W10]"
      ],
      "climatic / atmospheric": [
        "**Indonesia:** Forest conversion, peat drainage, and fires generate emissions; the overall fire burden must not be attributed exclusively to palm oil. [T1:1] [T1:W5]",
        "**Indonesia:** Palm-based biodiesel is not automatically climate-beneficial. Evaluated first-rotation scenarios produced no greenhouse-gas savings once measured exchanges and forest conversion were included; outcomes depended on plantation history and management. [T1:W4]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia — palm oil",
        "human_subsystem": "Growers, mills, refiners, and exporters supplying Indian buyers.",
        "natural_subsystem": "Plantation landscapes and their associated forests, peatlands, soils, and watersheds; the specific India-linked supply areas remain unidentified.",
        "geographic_scope": "Indonesia."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm oil",
        "human_subsystem": "Importers, processors, food and industrial users, consumers, and regulators.",
        "natural_subsystem": "Agricultural ecosystems and freshwater resources connected to India’s vegetable-oil consumption and production system; import-induced ecological changes are not quantified.",
        "geographic_scope": "India, including its maritime adjacency to Indonesia through the Andaman and Nicobar region."
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — commercial payments",
        "human_subsystem": "Importing firms and buyers paying for Indonesian products.",
        "natural_subsystem": "Agricultural and water-resource systems associated with the importing economy; payment-induced changes are not established.",
        "geographic_scope": "India."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia — commercial payments",
        "human_subsystem": "Exporters and upstream enterprises and households receiving income.",
        "natural_subsystem": "Production landscapes potentially affected by subsequent management and investment.",
        "geographic_scope": "Indonesia.",
        "description": "Payment directions are the expected financial counterparts of commercial trade, not independently traced banking transactions in the supplied evidence."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India.",
        "description": "Palm oil and covered palm products. India is a documented destination, but the supplied material does not provide a consistent bilateral time series or origin-to-buyer traceability. [T1:4] [T1:W2]"
      },
      {
        "category": "capital",
        "direction": "Indian buyers → Indonesian suppliers, potentially through intermediaries.",
        "description": "Commercial payments; values, timing, and intermediary locations require transaction data."
      },
      {
        "category": "matter",
        "direction": "Indonesian production landscapes → India, through consumption-based accounting.",
        "description": "Water use, land conversion, and emissions can be attributed to traded products. These are **embodied footprints**, not physical shipments of wastewater or carbon emissions. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and Indian consumers**",
        "description": "Participate at the production and consumption ends of the relationship."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Exporters, shipping intermediaries, Indian importers, and processors**",
        "description": "Arrange sourcing and commodity exchange."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian and Indian authorities**",
        "description": "Govern the exchange through applicable trade, product, and domestic-market rules. No specific bilateral policy effect is established by the supplied evidence."
      }
    ],
    "causes": {
      "economic": [
        "Indian food and industrial demand creates a market for Indonesian production. [T1:4]"
      ],
      "technological / infrastructural": [
        "Indonesian processing capacity and export logistics enable the documented trade. Historical processing expansion is documented, although its India-specific contribution is not quantified. [T1:2]"
      ],
      "ecological / biological": [
        "Productivity and plantation age in Indonesian supplying landscapes influence potential export availability. This is a supply mechanism, not an estimated India-specific causal effect. [T1:W11]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia, sending oil:** Access to Indian demand supports commercial sales and associated revenue; net income distribution remains unmeasured.",
        "**India, receiving oil:** Imports provide vegetable-oil supply. Effects on consumer prices, domestic oilseed producers, and net welfare require additional analysis."
      ],
      "ecological / biological": [
        "**Indonesia, sending oil:** Some production-related habitat impacts may be attributed to Indian consumption, but the share cannot be estimated without supply-chain tracing. National production impacts should not simply be assigned to India. [T1:1] [T1:W3]"
      ],
      "climatic / atmospheric": [
        "**Indonesia, emission origin; India, consumption-accounting destination:** India-bound products may carry attributed land-use and peat-related emissions. No bilateral footprint estimate is supplied, and those emissions do not become physical on-site emissions in India. [T1:1] [T1:4]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — palm oil",
        "human_subsystem": "Export-oriented growers, plantation firms, mills, refiners, traders, and regulators.",
        "natural_subsystem": "Supplying agroecosystems, forests, peatlands, soils, watersheds, and biodiversity.",
        "geographic_scope": "Indonesia, with export origins requiring subnational tracing."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and requirements",
        "human_subsystem": "Suppliers receiving revenue, sourcing instructions, and documentation requirements.",
        "natural_subsystem": "Production landscapes affected by how income and requirements influence management.",
        "geographic_scope": "Indonesia."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm oil",
        "human_subsystem": "Importers, processors, industrial users, and consumers. China is documented as a destination for processed Indonesian palm oil. [T1:2]",
        "natural_subsystem": "Oil-crop agroecosystems and water resources relevant to consumption and alternative domestic production; changes attributable to these imports are not measured.",
        "geographic_scope": "China."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — commercial payments",
        "human_subsystem": "Buyers financing purchases from Indonesian supply chains.",
        "natural_subsystem": "Agricultural and freshwater systems associated with the importing economy; payment-induced changes are unknown.",
        "geographic_scope": "China."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm oil",
        "human_subsystem": "Importers, processors, food businesses, and consumers. Pakistan is identified as a major destination. [T1:W2]",
        "natural_subsystem": "Agricultural land and catchments associated with the vegetable-oil system; import-induced environmental responses are not established.",
        "geographic_scope": "Pakistan."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — commercial payments",
        "human_subsystem": "Importing firms and downstream buyers.",
        "natural_subsystem": "Agricultural and water-resource systems connected to the importing economy; effects of expenditure are unquantified.",
        "geographic_scope": "Pakistan."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — palm oil",
        "human_subsystem": "Importers, food and industrial processors, biofuel businesses, consumers, and regulators. [T1:4]",
        "natural_subsystem": "European agricultural ecosystems and atmospheric conditions relevant to vegetable-oil substitution and fuel use; actual changes require analysis.",
        "geographic_scope": "EU member states, not Europe as a whole."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments and regulatory information",
        "human_subsystem": "Buyers, operators, policymakers, and certification-related actors.",
        "natural_subsystem": "Agricultural, biodiversity, and climate systems that environmental rules aim to protect.",
        "geographic_scope": "EU institutions and member states."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States — historical palm oil connection",
        "human_subsystem": "Importers and food, industrial, and biofuel users identified in the historical literature. [T1:4]",
        "natural_subsystem": "Agricultural ecosystems and environmental conditions associated with consumption and fuel use; destination-specific impacts are not supplied.",
        "geographic_scope": "United States, in the cited historical context."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States — payments and historical policy signals",
        "human_subsystem": "Commercial buyers and policymakers associated with bioenergy demand.",
        "natural_subsystem": "Agricultural and atmospheric systems relevant to biofuel production and climate objectives.",
        "geographic_scope": "United States; current trade magnitude is not established here."
      },
      {
        "role": "spillover",
        "system_scope": "candidate, not confirmed",
        "name": "Malaysian producing landscapes",
        "human_subsystem": "Malaysian plantation firms, smallholders, workers, regulators, and forest-dependent communities potentially affected if buyers change procurement between producers.",
        "natural_subsystem": "Oil palm landscapes, lowland forests, and peatlands, particularly in Malaysian Borneo.",
        "geographic_scope": "Malaysian production regions, including Sabah and Sarawak; specific affected locations remain unidentified.",
        "description": "Malaysia’s importance as a producer supports investigating this possibility, but **does not prove that Indonesia’s exports or overseas restrictions caused Malaysian production or land-use changes**. [T1:W7] A geographically adjacent country can be a third party to an Indonesia–EU interaction; that does not establish a separate bilateral flow."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, EU, and historically the United States.",
        "description": "Crude and processed palm products supplying food, industrial, and energy uses. Product composition and quantities should be disaggregated by destination and year. [T1:2] [T1:4] [T1:W2]"
      },
      {
        "category": "capital",
        "direction": "Distant buyers → Indonesian suppliers.",
        "description": "Payments for exported products. Their distribution among firms, growers, workers, and public authorities is not established by aggregate trade alone."
      },
      {
        "category": "information",
        "direction": "Overseas regulators and buyers → Indonesian suppliers; supplier documentation → overseas buyers.",
        "description": "Product specifications, sustainability requirements, and production-location or legality information. EUDR guidance establishes due-diligence requirements and potential information needs; it is not evidence that every supplier has complied. [T1:W24]"
      },
      {
        "category": "matter",
        "direction": "Indonesian production → distant consumption systems, through footprint accounting.",
        "description": "Embodied land use, water use, and attributed emissions associated with oil exports. A **grey water footprint** is a modeled dilution requirement, not a measured volume of polluted water transported overseas. [T1:1] [T1:4] No procurement shift or commodity flow involving the candidate Malaysian spillover system is established by the supplied evidence."
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and workers; overseas consumers**",
        "description": "Supply production and labour or generate final demand."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation groups, international traders, importers, and consumer-product companies**",
        "description": "Connect production to distant markets and determine sourcing practices. Investigated supply relationships connect specified Indonesian plantations with multinational buyers. [T1:W15]"
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesia and importing-country authorities**",
        "description": "Shape trade, renewable-energy incentives, environmental requirements, and dispute resolution. [T1:4] [T1:W24] [T1:W25]"
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, certification bodies, researchers, and advocacy organizations**",
        "description": "Set or evaluate standards and communicate environmental and social concerns. [T1:3] [T1:W19]"
      },
      {
        "level": "non-human agents",
        "name": "**Oil palms**",
        "description": "Age-dependent productivity affects upstream supply, although the biological processes operate locally. [T1:W11]"
      }
    ],
    "causes": {
      "economic": [
        "Distant food, cosmetics, industrial, and biofuel demand creates incentives for Indonesian production.",
        "International prices connect overseas markets with domestic investment and expansion decisions. [T1:4] [T1:W3]"
      ],
      "political / institutional": [
        "Historical European and US bioenergy policies contributed to external demand. [T1:4]",
        "Importer requirements and Indonesian certification rules shape market access and documentation. Their stated objectives are not equivalent to demonstrated environmental effectiveness. [T1:W22] [T1:W24]"
      ],
      "technological / infrastructural": [
        "Processing capacity, shipping, and supply-chain organization enable distant exchange.",
        "Traceability systems affect whether products can be linked to producing locations and assessed against buyer requirements. [T1:2] [T1:W24]"
      ],
      "cultural / social / demographic": [
        "Dietary and consumption changes in importing economies contribute to demand for vegetable oils and manufactured products. [T1:4]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia, sending oil:** Export markets generate commercial revenue, but aggregate earnings do not show who captures the benefits.",
        "**China, Pakistan, EU, and US, receiving oil:** Imports supply downstream industries and consumers; net welfare, substitution, and compliance-cost effects require destination-specific analysis.",
        "**Malaysia, candidate spillover:** Procurement changes could increase or decrease sales. Neither direction nor magnitude is established."
      ],
      "political / institutional": [
        "**Indonesia and EU:** Palm oil and biofuel governance has generated trade conflict. WTO dispute DS593 concerns renewable-energy and related biofuel measures, **not the EUDR**. [T1:W25]",
        "**EU operators and connected Indonesian suppliers:** Due-diligence arrangements create documentation and traceability responsibilities, but their realized effects need evaluation. [T1:W24]"
      ],
      "ecological / biological": [
        "**Indonesia, sending oil:** Overseas consumption can be associated with forest conversion, fragmentation, and biodiversity loss through particular supply chains; export-specific attribution requires tracing. [T1:1]",
        "**Indonesia, supplying certified markets:** One historical evaluation found reduced deforestation following RSPO certification, but no detected causal reduction in peatland forest loss or active fires. [T1:W19]",
        "**Malaysia, candidate spillover:** Additional or reduced land pressure is a hypothesis to test—not a demonstrated consequence."
      ],
      "hydrological": [
        "**Indonesia, production origin:** Water use and fertilizer-related pollution risks occur in supplying landscapes.",
        "**Distant receivers:** Consumption-based accounts can assign responsibility for those pressures, but do not demonstrate local water savings or environmental improvements in importing countries. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia, emission origin; distant receivers, attributed consumption:** Land conversion and peat-related emissions can undermine claimed climate benefits of imported palm-based fuels. This depends on production history and lifecycle assumptions, rather than palm oil origin alone. [T1:W4]"
      ],
      "cultural / social / demographic": [
        "**Indonesia, supplying communities and workers:** Export-linked production can support livelihoods while also exposing some groups to labour abuses and land-access losses.",
        "**Distant buyers:** Documented supply relationships create due-diligence and remedy responsibilities; findings from investigated plantations should not be generalized to every supplier. [T1:W15] [T1:W17]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Distant demand and demand from adjacent India can strengthen production, processing, and investment within Indonesia. Historical evidence links international market conditions with plantation expansion and forest loss, but does not establish that every expansion episode was export-driven. Domestic demand also acts on the same production system. [T1:2] [T1:W3] [T1:W2]",
    "**Displacement:** Restrictions in one destination may redirect products toward other markets or Indonesian consumption rather than eliminate production pressure. A historical counterfactual model estimated that 52% of high-deforestation palm oil otherwise destined for Europe would move to nonparticipating markets, including domestic use. This is a modeled result—not an observed EUDR outcome or proof that India received the redirected oil. [T1:W23]",
    "**Spatial tradeoffs:** Importing systems obtain vegetable-oil and industrial supplies, while Indonesian landscapes and communities bear much of the associated land-conversion, water, labour, and tenure burden. Indonesia also gains employment and income, so the comparison is not simply “foreign benefits versus domestic costs”; the distribution among Indonesian locations and social groups is central. [T1:1] [T1:W12] [T1:W13] [T1:W15]"
  ],
  "research_gaps": [
    "**Specify the research boundaries.** Which years, provinces, and sustainability outcomes are your priorities? Distinguish a national assessment from a study of particular concessions, watersheds, or communities.",
    "**Trace products and money together.** Connect producing areas to mills, corporate groups, traders, destinations, and payment recipients. This would permit separate estimates for India-bound pericoupling, distant exports, and domestic consumption.",
    "**Separate production impacts from export attribution.** Identify land-conversion dates, plantation ages, soil types, and final uses. Do not assign all national deforestation, fire damage, or water pressure to palm oil—or all palm oil impacts to exports.",
    "**Test spillovers rather than assume them.** Investigate whether procurement changes affect Malaysian output and land use. Regional descriptions of investment and environmental pressures do not establish specific country-to-country mechanisms. Certification spillovers also require attention to effects beyond certified properties. [T1:7] [T1:5]",
    "**Measure distributional outcomes.** Disaggregate independent and company-linked smallholders, workers, women, forest-dependent communities, and households with different tenure arrangements. Combine household and worker evidence with spatial environmental data. [T1:W13] [T1:W14] [T1:W15]",
    "**Evaluate governance using credible counterfactuals.** Distinguish legal requirements, certification uptake, compliance, and additional environmental protection. Assess policies across entire sourcing networks, including domestic and nonparticipating markets, rather than only compliant properties. [T1:W19] [T1:W20] [T1:W23]",
    "**Apply flow-based governance.** Following Liu (2023), connect land, labour, and environmental governance in Indonesia with buyer requirements, financial incentives, and producer support across destinations. This would help address impacts that place-based plantation regulation alone may miss."
  ],
  "evidence_coverage_note": "**Strongest available support:** Indonesian expansion and environmental pressures are supported by the Rulli summary and an independent historical mapping study. [T1:1] [T1:W3] Differentiated livelihood outcomes are supported by district- and village-level studies, although their populations, periods, and methods differ. [T1:W12] [T1:W13]\n\n**Uneven geographic coverage:** Export directions are documented, but bilateral financial flows, destination-specific footprints, and environmental responses within receiving countries are much less developed. [T1:2] [T1:4] [T1:W2] Malaysia remains a candidate spillover system: its producer status is supported, but a causal procurement or land-use response to Indonesia’s trade is not. [T1:W7]\n\n**Evidence types must remain separate:** Water-footprint estimates are not equivalent to measured water-quality deterioration. [T1:1] [T1:W10] The USDA outlook contains forecasts and assumptions, while the European restriction study reports modeled historical counterfactuals. Neither is treated here as a completed outcome. [T1:W1] [T1:W23] Legal and regulatory sources establish obligations, not proven sustainability improvements. [T1:W22] [T1:W24]\n\n**Inferred without direct transaction-level support:** Return payments, domestic reinvestment pathways, and potential Malaysian responses are analytical mechanisms rather than newly established empirical findings. Likewise, the labour and land-rights investigations substantiate conditions at specified sites and supply relationships, not national prevalence. [T1:W15] [T1:W17] The analysis therefore provides a research structure, not a quantified causal assessment of Indonesia’s palm oil sector.",
  "raw_text": "## 1. Coupling Classification\n\nThis is a **national-scale scoping analysis**, with Indonesia treated as the focal coupled human and natural system (CHANS). Because your description does not specify a study period or particular production regions, the findings below retain their source-specific dates and distinguish documented impacts from mechanisms requiring further testing.\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, employment, land governance, and interactions with forests, peatlands, biodiversity, and water occur within Indonesia. These within-country interactions are essential for understanding sustainability—not all production pressure can be attributed to exports.\n- **Pericoupling:** Indonesia exports palm oil to **India**, which is adjacent to Indonesia under the supplied maritime-boundary definition. The trade is independently documented, so this classification rests on an actual flow, not adjacency alone. [T1:4] [T1:W2]\n- **Telecoupling:** Palm oil exports connect Indonesia with distant consumption systems, including **China, Pakistan, the European Union, and—in the historical literature—the United States**. Commodity flows are accompanied by financial exchanges, regulatory information, and environmental footprints attributed to consumption. [T1:2] [T1:4]\n\n**Boundary distinction:** Although a supplied passage labels India a telecoupled receiver, the maritime-adjacency convention used here places Indonesia–India trade under **pericoupling**. It should not also be counted as telecoupling at this same national scale.\n\nThe principal relevant telecoupling category from Liu et al. (2013) is **trade**. Foreign investment is an additional process to investigate, but ownership links alone do not establish the timing or magnitude of investment flows.\n\n## 2. Intracoupling Analysis — Within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia**\n- **Human subsystem:** Independent and company-linked smallholders; private and state-owned plantation enterprises; workers; mills and refineries; domestic food and biodiesel industries; consumers; national and subnational governments; and forest-dependent communities.\n- **Natural subsystem:** Oil palm agroecosystems, tropical forests, peatlands, mineral soils, rivers, groundwater, and associated biodiversity.\n- **Geographic scope:** Indonesia’s national territory. The literature identifies Sumatra and Kalimantan as major production regions; Papua is also important when considering remaining forests and potential expansion. [T1:2] [T1:W18]\n\nAt this boundary, even long-distance shipments between Indonesian islands are **intracoupling**. A province-level study could classify those same movements differently.\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Plantations → Indonesian mills and refineries → domestic food and industrial users.\n- **Description:** Fresh fruit bunches, crude palm oil, and refined products. The supplied evidence documents substantial processing-capacity expansion and domestic consumption, but does not provide a complete internal shipment network. [T1:2] [T1:W2]\n\n**Matter Flow**\n- **Direction:** Fertilizer applications → plantation soils and palms → groundwater and streams.\n- **Description:** Nutrient uptake and losses, including nitrogen, phosphorus, and potassium. Their magnitude depends on fertilizer practices, soil texture, rainfall, and hydrological conditions. [T1:W10]\n\n**Capital Flow**\n- **Direction:** Indonesian mills, processors, and firms → growers, workers, suppliers, and domestic investment.\n- **Description:** Crop payments, wages, operating expenditure, and potential reinvestment. These are relevant transaction pathways, but their aggregate magnitudes and distribution are not supplied.\n\n**Energy Flow**\n- **Direction:** Indonesian palm-based fuel production → domestic fuel distribution and users.\n- **Description:** Chemical energy carried by palm-based biodiesel. Domestic biofuel demand interacts with the availability of oil for food and exports; forecast blending assumptions should not be treated as observed consumption. [T1:8] [T1:W1]\n\n**Information Flow**\n- **Direction:** Regulators, researchers, certification bodies, and farmer organizations ↔ producers and processors.\n- **Description:** Agricultural advice, environmental monitoring, certification requirements, and traceability information. Indonesia’s revised ISPO framework establishes obligations and assistance provisions, but does not itself demonstrate implementation or uptake. [T1:W22]\n\n**People Flow**\n- **Direction:** Plantation communities and households ↔ plantations and processing workplaces.\n- **Description:** Labour movement and employment within Indonesia. The evidence documents plantation working conditions, but does not establish a national migration matrix. [T1:W15] [T1:W16]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders, workers, and local residents:** Make production and livelihood decisions, supply labour, and experience changes in income, land access, health, and environmental conditions. [T1:W13] [T1:W14]\n- [Firms / traders / corporations] **Plantation companies, mills, refiners, and domestic buyers:** Determine sourcing, investment, management practices, processing, and employment conditions.\n- [Governments / policymakers] **National, provincial, and district authorities:** Regulate land allocation, environmental protection, labour conditions, certification, and domestic fuel demand. [T1:W22]\n- [Organizations / NGOs] **Farmer cooperatives, unions, researchers, certification organizations, and civil society:** Support collective action, generate evidence, monitor practices, and influence accountability. [T1:W16] [T1:W22]\n- [Non-human agents] **Oil palms and associated vegetation:** Biological processes—including age-dependent productivity and nutrient uptake—mediate production and environmental outcomes. Harvested palm oil is a **flow**, rather than an agent. [T1:W10] [T1:W11]\n\n### 2.4 Causes\n\n**Economic**\n- Demand for agricultural income, employment, domestic food products, and fuel encourages production.\n- Prices influence expansion incentives: historical analysis found associations between lower palm oil prices, reduced industrial plantation development, and lower forest loss. [T1:W3]\n\n**Political / Institutional**\n- Land allocation, licensing, tenure arrangements, and enforcement shape where and how plantations develop.\n- ISPO certification requirements influence management and documentation obligations; legal requirements should be distinguished from verified compliance. [T1:W18] [T1:W22]\n\n**Technological / Infrastructural**\n- Milling, refining, transport, and market access facilitate production and commercialization.\n- Replanting and improved planting material affect future production from existing plantation areas. [T1:2] [T1:W11]\n\n**Ecological / Biological**\n- Palm age, nutrient requirements, vegetation management, and ecosystem functions affect yields and input requirements. [T1:W9] [T1:W10] [T1:W11]\n\n**Hydrological**\n- Seasonal water availability and differences in soils and groundwater pathways influence production constraints and nutrient transport. These conditions vary between landscapes. [T1:1] [T1:W10]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia:** Historical expansion increased agricultural labour returns, household spending, and local public revenues in a district-level study covering 2002–2015. These findings do not imply that every household benefited equally. [T1:W12]\n- **Indonesia:** Financing constraints and ageing plantations create different risks for different smallholder groups. [T1:W14]\n\n**Ecological / Biological**\n- **Indonesia:** Forest conversion and fragmentation reduce habitat and threaten forest-dependent species. Approximately 3.09 million hectares of primary forest lost during 2001–2019 were ultimately converted to oil palm; this is not equivalent to all Indonesian forest loss being caused by palm oil. [T1:W3] [T1:W7]\n- **Indonesia:** Existing plantations offer opportunities for ecological improvement. A Jambi tree-island experiment increased biodiversity and ecosystem functioning without reducing yield at the overall plantation-landscape scale, but cannot substitute for conserving natural forests. [T1:W8]\n- **Indonesia:** Domestic consumption is consequential: the supplied Trase analysis attributed 67% of assessed **multi-year deforestation exposure** to domestic demand. This is not a share of forest cleared in a single year. [T1:W2]\n\n**Cultural / Social / Demographic**\n- **Indonesia:** Welfare outcomes vary with prior livelihoods, market integration, and forest dependence. Remote, forested subsistence-oriented villages experienced less favourable outcomes than more market-oriented villages in the Kalimantan study. [T1:W13]\n- **Indonesia:** Investigations at specified plantations document labour abuses, gender inequalities, land-access losses, and inadequate consultation. These findings are serious but are not nationally representative prevalence estimates. [T1:W15] [T1:W17]\n\n**Hydrological**\n- **Indonesia:** Fertilizer use creates potential nutrient-pollution pressures and water-footprint burdens. However, one mature-plantation study in Riau found low stream nutrient concentrations and no eutrophication under its observed conditions. Pollution should therefore be measured rather than assumed uniformly. [T1:1] [T1:W10]\n\n**Climatic / Atmospheric**\n- **Indonesia:** Forest conversion, peat drainage, and fires generate emissions; the overall fire burden must not be attributed exclusively to palm oil. [T1:1] [T1:W5]\n- **Indonesia:** Palm-based biodiesel is not automatically climate-beneficial. Evaluated first-rotation scenarios produced no greenhouse-gas savings once measured exchanges and forest conversion were included; outcomes depended on plantation history and management. [T1:W4]\n\n## 3. Pericoupling Analysis — Indonesia and India\n\n### 3.1 Systems Identification\n\n**Sending System (adjacent): Indonesia — palm oil**\n- **Human subsystem:** Growers, mills, refiners, and exporters supplying Indian buyers.\n- **Natural subsystem:** Plantation landscapes and their associated forests, peatlands, soils, and watersheds; the specific India-linked supply areas remain unidentified.\n- **Geographic scope:** Indonesia.\n\n**Receiving System (adjacent): India — palm oil**\n- **Human subsystem:** Importers, processors, food and industrial users, consumers, and regulators.\n- **Natural subsystem:** Agricultural ecosystems and freshwater resources connected to India’s vegetable-oil consumption and production system; import-induced ecological changes are not quantified.\n- **Geographic scope:** India, including its maritime adjacency to Indonesia through the Andaman and Nicobar region.\n\n**Sending System (adjacent): India — commercial payments**\n- **Human subsystem:** Importing firms and buyers paying for Indonesian products.\n- **Natural subsystem:** Agricultural and water-resource systems associated with the importing economy; payment-induced changes are not established.\n- **Geographic scope:** India.\n\n**Receiving System (adjacent): Indonesia — commercial payments**\n- **Human subsystem:** Exporters and upstream enterprises and households receiving income.\n- **Natural subsystem:** Production landscapes potentially affected by subsequent management and investment.\n- **Geographic scope:** Indonesia.\n\nPayment directions are the expected financial counterparts of commercial trade, not independently traced banking transactions in the supplied evidence.\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India.\n- **Description:** Palm oil and covered palm products. India is a documented destination, but the supplied material does not provide a consistent bilateral time series or origin-to-buyer traceability. [T1:4] [T1:W2]\n\n**Capital Flow**\n- **Direction:** Indian buyers → Indonesian suppliers, potentially through intermediaries.\n- **Description:** Commercial payments; values, timing, and intermediary locations require transaction data.\n\n**Matter Flow**\n- **Direction:** Indonesian production landscapes → India, through consumption-based accounting.\n- **Description:** Water use, land conversion, and emissions can be attributed to traded products. These are **embodied footprints**, not physical shipments of wastewater or carbon emissions. [T1:1] [T1:4]\n\n### 3.3 Agents\n\n- [Individuals / households] **Indonesian growers and Indian consumers:** Participate at the production and consumption ends of the relationship.\n- [Firms / traders / corporations] **Exporters, shipping intermediaries, Indian importers, and processors:** Arrange sourcing and commodity exchange.\n- [Governments / policymakers] **Indonesian and Indian authorities:** Govern the exchange through applicable trade, product, and domestic-market rules. No specific bilateral policy effect is established by the supplied evidence.\n\n### 3.4 Causes\n\n**Economic**\n- Indian food and industrial demand creates a market for Indonesian production. [T1:4]\n\n**Technological / Infrastructural**\n- Indonesian processing capacity and export logistics enable the documented trade. Historical processing expansion is documented, although its India-specific contribution is not quantified. [T1:2]\n\n**Ecological / Biological**\n- Productivity and plantation age in Indonesian supplying landscapes influence potential export availability. This is a supply mechanism, not an estimated India-specific causal effect. [T1:W11]\n\n### 3.5 Effects\n\n**Economic**\n- **Indonesia, sending oil:** Access to Indian demand supports commercial sales and associated revenue; net income distribution remains unmeasured.\n- **India, receiving oil:** Imports provide vegetable-oil supply. Effects on consumer prices, domestic oilseed producers, and net welfare require additional analysis.\n\n**Ecological / Biological**\n- **Indonesia, sending oil:** Some production-related habitat impacts may be attributed to Indian consumption, but the share cannot be estimated without supply-chain tracing. National production impacts should not simply be assigned to India. [T1:1] [T1:W3]\n\n**Climatic / Atmospheric**\n- **Indonesia, emission origin; India, consumption-accounting destination:** India-bound products may carry attributed land-use and peat-related emissions. No bilateral footprint estimate is supplied, and those emissions do not become physical on-site emissions in India. [T1:1] [T1:4]\n\n## 4. Telecoupling Analysis — Distant Production–Consumption Connections\n\n### 4.1 Systems Identification\n\nRoles below distinguish oil exports from return payments and information. Commercial payment flows remain inferred unless transaction data are available.\n\n**Sending System (distant): Indonesia — palm oil**\n- **Human subsystem:** Export-oriented growers, plantation firms, mills, refiners, traders, and regulators.\n- **Natural subsystem:** Supplying agroecosystems, forests, peatlands, soils, watersheds, and biodiversity.\n- **Geographic scope:** Indonesia, with export origins requiring subnational tracing.\n\n**Receiving System (distant): Indonesia — payments and requirements**\n- **Human subsystem:** Suppliers receiving revenue, sourcing instructions, and documentation requirements.\n- **Natural subsystem:** Production landscapes affected by how income and requirements influence management.\n- **Geographic scope:** Indonesia.\n\n**Receiving System (distant): China — palm oil**\n- **Human subsystem:** Importers, processors, industrial users, and consumers. China is documented as a destination for processed Indonesian palm oil. [T1:2]\n- **Natural subsystem:** Oil-crop agroecosystems and water resources relevant to consumption and alternative domestic production; changes attributable to these imports are not measured.\n- **Geographic scope:** China.\n\n**Sending System (distant): China — commercial payments**\n- **Human subsystem:** Buyers financing purchases from Indonesian supply chains.\n- **Natural subsystem:** Agricultural and freshwater systems associated with the importing economy; payment-induced changes are unknown.\n- **Geographic scope:** China.\n\n**Receiving System (distant): Pakistan — palm oil**\n- **Human subsystem:** Importers, processors, food businesses, and consumers. Pakistan is identified as a major destination. [T1:W2]\n- **Natural subsystem:** Agricultural land and catchments associated with the vegetable-oil system; import-induced environmental responses are not established.\n- **Geographic scope:** Pakistan.\n\n**Sending System (distant): Pakistan — commercial payments**\n- **Human subsystem:** Importing firms and downstream buyers.\n- **Natural subsystem:** Agricultural and water-resource systems connected to the importing economy; effects of expenditure are unquantified.\n- **Geographic scope:** Pakistan.\n\n**Receiving System (distant): European Union — palm oil**\n- **Human subsystem:** Importers, food and industrial processors, biofuel businesses, consumers, and regulators. [T1:4]\n- **Natural subsystem:** European agricultural ecosystems and atmospheric conditions relevant to vegetable-oil substitution and fuel use; actual changes require analysis.\n- **Geographic scope:** EU member states, not Europe as a whole.\n\n**Sending System (distant): European Union — payments and regulatory information**\n- **Human subsystem:** Buyers, operators, policymakers, and certification-related actors.\n- **Natural subsystem:** Agricultural, biodiversity, and climate systems that environmental rules aim to protect.\n- **Geographic scope:** EU institutions and member states.\n\n**Receiving System (distant): United States — historical palm oil connection**\n- **Human subsystem:** Importers and food, industrial, and biofuel users identified in the historical literature. [T1:4]\n- **Natural subsystem:** Agricultural ecosystems and environmental conditions associated with consumption and fuel use; destination-specific impacts are not supplied.\n- **Geographic scope:** United States, in the cited historical context.\n\n**Sending System (distant): United States — payments and historical policy signals**\n- **Human subsystem:** Commercial buyers and policymakers associated with bioenergy demand.\n- **Natural subsystem:** Agricultural and atmospheric systems relevant to biofuel production and climate objectives.\n- **Geographic scope:** United States; current trade magnitude is not established here.\n\n**Spillover System — Candidate, not confirmed: Malaysian producing landscapes**\n- **Human subsystem:** Malaysian plantation firms, smallholders, workers, regulators, and forest-dependent communities potentially affected if buyers change procurement between producers.\n- **Natural subsystem:** Oil palm landscapes, lowland forests, and peatlands, particularly in Malaysian Borneo.\n- **Geographic scope:** Malaysian production regions, including Sabah and Sarawak; specific affected locations remain unidentified.\n\nMalaysia’s importance as a producer supports investigating this possibility, but **does not prove that Indonesia’s exports or overseas restrictions caused Malaysian production or land-use changes**. [T1:W7] A geographically adjacent country can be a third party to an Indonesia–EU interaction; that does not establish a separate bilateral flow.\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, EU, and historically the United States.\n- **Description:** Crude and processed palm products supplying food, industrial, and energy uses. Product composition and quantities should be disaggregated by destination and year. [T1:2] [T1:4] [T1:W2]\n\n**Capital Flow**\n- **Direction:** Distant buyers → Indonesian suppliers.\n- **Description:** Payments for exported products. Their distribution among firms, growers, workers, and public authorities is not established by aggregate trade alone.\n\n**Information Flow**\n- **Direction:** Overseas regulators and buyers → Indonesian suppliers; supplier documentation → overseas buyers.\n- **Description:** Product specifications, sustainability requirements, and production-location or legality information. EUDR guidance establishes due-diligence requirements and potential information needs; it is not evidence that every supplier has complied. [T1:W24]\n\n**Matter Flow**\n- **Direction:** Indonesian production → distant consumption systems, through footprint accounting.\n- **Description:** Embodied land use, water use, and attributed emissions associated with oil exports. A **grey water footprint** is a modeled dilution requirement, not a measured volume of polluted water transported overseas. [T1:1] [T1:4]\n\nNo procurement shift or commodity flow involving the candidate Malaysian spillover system is established by the supplied evidence.\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers; overseas consumers:** Supply production and labour or generate final demand.\n- [Firms / traders / corporations] **Plantation groups, international traders, importers, and consumer-product companies:** Connect production to distant markets and determine sourcing practices. Investigated supply relationships connect specified Indonesian plantations with multinational buyers. [T1:W15]\n- [Governments / policymakers] **Indonesia and importing-country authorities:** Shape trade, renewable-energy incentives, environmental requirements, and dispute resolution. [T1:4] [T1:W24] [T1:W25]\n- [Organizations / NGOs] **RSPO, certification bodies, researchers, and advocacy organizations:** Set or evaluate standards and communicate environmental and social concerns. [T1:3] [T1:W19]\n- [Non-human agents] **Oil palms:** Age-dependent productivity affects upstream supply, although the biological processes operate locally. [T1:W11]\n\n### 4.4 Causes\n\n**Economic**\n- Distant food, cosmetics, industrial, and biofuel demand creates incentives for Indonesian production.\n- International prices connect overseas markets with domestic investment and expansion decisions. [T1:4] [T1:W3]\n\n**Political / Institutional**\n- Historical European and US bioenergy policies contributed to external demand. [T1:4]\n- Importer requirements and Indonesian certification rules shape market access and documentation. Their stated objectives are not equivalent to demonstrated environmental effectiveness. [T1:W22] [T1:W24]\n\n**Technological / Infrastructural**\n- Processing capacity, shipping, and supply-chain organization enable distant exchange.\n- Traceability systems affect whether products can be linked to producing locations and assessed against buyer requirements. [T1:2] [T1:W24]\n\n**Cultural / Social / Demographic**\n- Dietary and consumption changes in importing economies contribute to demand for vegetable oils and manufactured products. [T1:4]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia, sending oil:** Export markets generate commercial revenue, but aggregate earnings do not show who captures the benefits.\n- **China, Pakistan, EU, and US, receiving oil:** Imports supply downstream industries and consumers; net welfare, substitution, and compliance-cost effects require destination-specific analysis.\n- **Malaysia, candidate spillover:** Procurement changes could increase or decrease sales. Neither direction nor magnitude is established.\n\n**Political / Institutional**\n- **Indonesia and EU:** Palm oil and biofuel governance has generated trade conflict. WTO dispute DS593 concerns renewable-energy and related biofuel measures, **not the EUDR**. [T1:W25]\n- **EU operators and connected Indonesian suppliers:** Due-diligence arrangements create documentation and traceability responsibilities, but their realized effects need evaluation. [T1:W24]\n\n**Ecological / Biological**\n- **Indonesia, sending oil:** Overseas consumption can be associated with forest conversion, fragmentation, and biodiversity loss through particular supply chains; export-specific attribution requires tracing. [T1:1]\n- **Indonesia, supplying certified markets:** One historical evaluation found reduced deforestation following RSPO certification, but no detected causal reduction in peatland forest loss or active fires. [T1:W19]\n- **Malaysia, candidate spillover:** Additional or reduced land pressure is a hypothesis to test—not a demonstrated consequence.\n\n**Hydrological**\n- **Indonesia, production origin:** Water use and fertilizer-related pollution risks occur in supplying landscapes.\n- **Distant receivers:** Consumption-based accounts can assign responsibility for those pressures, but do not demonstrate local water savings or environmental improvements in importing countries. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia, emission origin; distant receivers, attributed consumption:** Land conversion and peat-related emissions can undermine claimed climate benefits of imported palm-based fuels. This depends on production history and lifecycle assumptions, rather than palm oil origin alone. [T1:W4]\n\n**Cultural / Social / Demographic**\n- **Indonesia, supplying communities and workers:** Export-linked production can support livelihoods while also exposing some groups to labour abuses and land-access losses.\n- **Distant buyers:** Documented supply relationships create due-diligence and remedy responsibilities; findings from investigated plantations should not be generalized to every supplier. [T1:W15] [T1:W17]\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Distant demand and demand from adjacent India can strengthen production, processing, and investment within Indonesia. Historical evidence links international market conditions with plantation expansion and forest loss, but does not establish that every expansion episode was export-driven. Domestic demand also acts on the same production system. [T1:2] [T1:W3] [T1:W2]\n\n- **Displacement:** Restrictions in one destination may redirect products toward other markets or Indonesian consumption rather than eliminate production pressure. A historical counterfactual model estimated that 52% of high-deforestation palm oil otherwise destined for Europe would move to nonparticipating markets, including domestic use. This is a modeled result—not an observed EUDR outcome or proof that India received the redirected oil. [T1:W23]\n\n- **Spatial tradeoffs:** Importing systems obtain vegetable-oil and industrial supplies, while Indonesian landscapes and communities bear much of the associated land-conversion, water, labour, and tenure burden. Indonesia also gains employment and income, so the comparison is not simply “foreign benefits versus domestic costs”; the distribution among Indonesian locations and social groups is central. [T1:1] [T1:W12] [T1:W13] [T1:W15]\n\n## 6. Research Gaps and Suggestions\n\n1. **Specify the research boundaries.** Which years, provinces, and sustainability outcomes are your priorities? Distinguish a national assessment from a study of particular concessions, watersheds, or communities.\n\n2. **Trace products and money together.** Connect producing areas to mills, corporate groups, traders, destinations, and payment recipients. This would permit separate estimates for India-bound pericoupling, distant exports, and domestic consumption.\n\n3. **Separate production impacts from export attribution.** Identify land-conversion dates, plantation ages, soil types, and final uses. Do not assign all national deforestation, fire damage, or water pressure to palm oil—or all palm oil impacts to exports.\n\n4. **Test spillovers rather than assume them.** Investigate whether procurement changes affect Malaysian output and land use. Regional descriptions of investment and environmental pressures do not establish specific country-to-country mechanisms. Certification spillovers also require attention to effects beyond certified properties. [T1:7] [T1:5]\n\n5. **Measure distributional outcomes.** Disaggregate independent and company-linked smallholders, workers, women, forest-dependent communities, and households with different tenure arrangements. Combine household and worker evidence with spatial environmental data. [T1:W13] [T1:W14] [T1:W15]\n\n6. **Evaluate governance using credible counterfactuals.** Distinguish legal requirements, certification uptake, compliance, and additional environmental protection. Assess policies across entire sourcing networks, including domestic and nonparticipating markets, rather than only compliant properties. [T1:W19] [T1:W20] [T1:W23]\n\n7. **Apply flow-based governance.** Following Liu (2023), connect land, labour, and environmental governance in Indonesia with buyer requirements, financial incentives, and producer support across destinations. This would help address impacts that place-based plantation regulation alone may miss.\n\n## 7. Evidence Coverage\n\n**Strongest available support:** Indonesian expansion and environmental pressures are supported by the Rulli summary and an independent historical mapping study. [T1:1] [T1:W3] Differentiated livelihood outcomes are supported by district- and village-level studies, although their populations, periods, and methods differ. [T1:W12] [T1:W13]\n\n**Uneven geographic coverage:** Export directions are documented, but bilateral financial flows, destination-specific footprints, and environmental responses within receiving countries are much less developed. [T1:2] [T1:4] [T1:W2] Malaysia remains a candidate spillover system: its producer status is supported, but a causal procurement or land-use response to Indonesia’s trade is not. [T1:W7]\n\n**Evidence types must remain separate:** Water-footprint estimates are not equivalent to measured water-quality deterioration. [T1:1] [T1:W10] The USDA outlook contains forecasts and assumptions, while the European restriction study reports modeled historical counterfactuals. Neither is treated here as a completed outcome. [T1:W1] [T1:W23] Legal and regulatory sources establish obligations, not proven sustainability improvements. [T1:W22] [T1:W24]\n\n**Inferred without direct transaction-level support:** Return payments, domestic reinvestment pathways, and potential Malaysian responses are analytical mechanisms rather than newly established empirical findings. Likewise, the labour and land-rights investigations substantiate conditions at specified sites and supply relationships, not national prevalence. [T1:W15] [T1:W17] The analysis therefore provides a research structure, not a quantified causal assessment of Indonesia’s palm oil sector.",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
    "core_subnational_regions": "Riau, Jambi",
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
      "USA"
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
