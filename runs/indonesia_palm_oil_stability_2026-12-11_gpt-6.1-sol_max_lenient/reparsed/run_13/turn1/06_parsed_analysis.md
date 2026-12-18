# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "Following Liu et al. (2013) and Liu (2017), this is a **provisional national-scale assessment**, with Indonesia as the focal coupled human and natural system (CHANS). The historical studies, recent trade statistics, and policy documents supplied describe different periods and should not be treated as one contemporaneous dataset.\n\n- **Intracoupling:** Plantation establishment, farming, processing, domestic consumption, employment, and interactions with forests, peatlands, soils, and waterways occur within Indonesia. Domestic food and biodiesel demand must be analyzed alongside exports—not all production impacts can be attributed to foreign consumption. [T1:W2]\n- **Pericoupling:** Actual palm-product shipments connect Indonesia with **India and Malaysia**. Under the supplied country-adjacency classification, India is adjacent through a maritime boundary; its imports therefore count as pericoupling at this scale, despite potentially long shipping routes. Australian funding for an Indonesian palm-waste project provides an additional, smaller pericoupled connection. [T1:W2] [T1:W25]\n- **Telecoupling:** Exports connect Indonesia with distant markets, including **China, Pakistan, the European Union, Bangladesh, and the United States**. Reverse payments and exchanges of sourcing requirements connect these systems in the opposite direction. The principal telecoupling category is **trade**. [T1:W2]\n\n**Economic context:** GAPKI reports 2025 exports of **32.343 million tonnes across several palm-derived product categories**, earning **US$35.87 billion**. These industry estimates include adjacent and distant destinations; they are neither crude-palm-oil-only figures nor measures of sustainability performance. [T1:W2]",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia",
        "human_subsystem": "Independent and company-linked smallholders, plantation companies, workers, Indigenous communities, mills, refineries, biodiesel producers, domestic consumers, and national and subnational authorities.",
        "natural_subsystem": "Oil-palm agroecosystems, remaining tropical forests, peatlands, mineral soils, biodiversity, groundwater, and river basins.",
        "geographic_scope": "Indonesia nationally, with important production landscapes in Sumatra and Kalimantan and additional development and impact concerns in Indonesian Papua. [T1:2] [T1:W7]",
        "description": "At this national boundary, movements between Indonesian provinces remain **intracoupling**. They would become pericoupling or telecoupling only under a consistently redefined subnational system boundary."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesian plantations → domestic mills → refineries, domestic users, and export terminals.",
        "description": "Fresh fruit bunches, crude palm oil, kernel products, and processed derivatives. The domestic segments of export supply chains remain within-system flows. [T1:2] [T1:W2]"
      },
      {
        "category": "matter",
        "direction": "Plantation and processing activities → Indonesian soils and waterways.",
        "description": "Nutrients, sediment, and waste streams. Their magnitude depends on location and management; the Kais watershed study models increased runoff, nutrient loading, and sediment following plantation development. [T1:W7]"
      },
      {
        "category": "energy",
        "direction": "Domestic palm-based bioenergy producers → Indonesian fuel users.",
        "description": "Energy supplied through biodiesel. Domestic biodiesel demand is an important use of Indonesian palm oil and interacts with export availability. [T1:W2] [T1:W24]"
      },
      {
        "category": "capital",
        "direction": "Domestic buyers and exporters → producers, workers, households, and public funds → domestic spending and investment.",
        "description": "Product payments, wages, agricultural returns, public revenues, and biodiesel incentives. The distribution of export income among these recipients requires separate measurement. [T1:W9] [T1:W24]"
      },
      {
        "category": "information",
        "direction": "Researchers and extension providers → farmers; producers and processors → domestic certification and oversight institutions.",
        "description": "Agronomic recommendations, production information, and required sustainability documentation. Improved agronomy has been tested experimentally, while ISPO establishes information and oversight requirements. [T1:W14] [T1:W20]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders, workers, Indigenous residents, and domestic consumers**",
        "description": "Make production, labor, consumption, and land-use decisions; experience benefits and costs differently."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, mills, refiners, traders, and biodiesel producers**",
        "description": "Organize production, processing, purchasing, and investment."
      },
      {
        "level": "governments / policymakers",
        "name": "**National and subnational authorities**",
        "description": "Shape licensing, land tenure, environmental protection, labor enforcement, certification, and biofuel incentives."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Farmer organizations, researchers, certification bodies, and civil-society organizations**",
        "description": "Provide knowledge, representation, monitoring, and scrutiny."
      },
      {
        "level": "non-human agents",
        "name": "**Oil palms**",
        "description": "Growth, fruit production, and nutrient uptake biologically mediate yields and resource demands; their role is not merely that of a traded resource. [T1:W14]"
      }
    ],
    "causes": {
      "economic": [
        "Domestic food, industrial, and biodiesel demand, together with agricultural profitability, incentivize production. Smallholder productivity improvements can also increase profits on existing land. [T1:W2] [T1:W14]"
      ],
      "political / institutional": [
        "Land allocation, recognition of customary rights, enforcement, biodiesel incentives, and sustainability requirements shape production decisions and their consequences. ISPO’s 2025 revision expands certification obligations across the value chain. [T1:W11] [T1:W20] [T1:W24]"
      ],
      "technological / infrastructural": [
        "Milling and refining capacity, access to agronomic advice, and management practices affect the ability to produce and process palm oil. [T1:2] [T1:W14]"
      ],
      "cultural / social / demographic": [
        "Existing livelihood strategies and dependence on forests influence whether communities adopt, benefit from, or contest plantation development. [T1:W10] [T1:W11]"
      ],
      "hydrological": [
        "Water availability, seasonal scarcity, and peat drainage condition environmental risks. Peat rewetting is consequently an important fire-prevention intervention, although modeled restoration benefits should not be mistaken for completed outcomes. [T1:1] [T1:W6]"
      ],
      "geological / geomorphological": [
        "Peat versus mineral soils strongly influence the greenhouse-gas consequences of cultivation. [T1:W5]"
      ]
    },
    "effects": {
      "economic": [
        "Producing districts can gain agricultural employment, household expenditure growth, poverty reduction, and public revenues. These gains are documented for particular historical periods, not guaranteed for every plantation or household. [T1:W9]",
        "Improved agronomy increased profits by approximately 20% across the smallholder fields studied, demonstrating a potential alternative to increasing output solely through expansion. Avoided deforestation was not directly measured. [T1:W14]"
      ],
      "ecological / biological": [
        "A satellite-based study found that approximately **3.09 million hectares of primary forest lost during 2001–2019 ultimately became oil-palm plantations**. This is not an estimate of all Indonesian deforestation being caused by palm oil. [T1:W3]",
        "Restoration within existing plantations can improve biodiversity and ecosystem functioning: a Sumatra tree-island experiment found improvements without a statistically significant yield reduction at the broader scale assessed. This does not substitute for protecting intact forests. [T1:W8]"
      ],
      "cultural / social / demographic": [
        "Welfare effects are heterogeneous: market-integrated Kalimantan villages generally performed better than comparable villages without plantation development, while remote, forest-dependent villages experienced worse outcomes. [T1:W10]",
        "Investigated communities and workplaces experienced customary-land losses, inadequate consultation, labor abuses, and gendered burdens. These reports establish harms in the studied cases, not their current nationwide prevalence. [T1:W11] [T1:W12]"
      ],
      "hydrological": [
        "In the Kais River watershed, simulations estimated a **21% increase in surface runoff** and a **144% increase in total phosphorus** following plantation development. These are watershed-model results, not national measurements. [T1:W7]"
      ],
      "climatic / atmospheric": [
        "Forest conversion and peat cultivation can undermine claimed biofuel climate benefits. In the studied Indonesian production systems, first-rotation biodiesel did not deliver greenhouse-gas savings relative to fossil diesel when the full production cycle and forest conversion were included. [T1:W5]",
        "Fire creates additional health and climate costs, but national fire losses cannot be attributed entirely to oil palm. [T1:W6]"
      ],
      "geological / geomorphological": [
        "Land-cover change can increase erosion and sediment delivery. The Kais watershed simulations estimated a 16.9% increase in sediment yield. [T1:W7]"
      ],
      "technological / infrastructural": [
        "Waste-treatment innovation is being tested. An East Kalimantan pilot processes mill effluent and empty fruit bunches into compost; installation and initial operation are documented, but numerical emissions savings remain under assessment. [T1:W25]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia — palm products",
        "human_subsystem": "Producers, mills, processors, and exporters supplying adjacent markets.",
        "natural_subsystem": "Production landscapes, forests, peatlands, soils, and watersheds.",
        "geographic_scope": "Indonesia; specific shipment origins require tracing."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia — payments and project funding",
        "human_subsystem": "Exporting firms, supplying producers, and waste-treatment project partners.",
        "natural_subsystem": "Palm-production landscapes and the environments potentially affected by waste treatment.",
        "geographic_scope": "Indonesia nationally; the documented pilot is in East Kalimantan."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm products",
        "human_subsystem": "Palm-product importers, processors, and consumers.",
        "natural_subsystem": "Cropland and freshwater systems relevant to vegetable-oil production and processing; importer-side changes are unquantified.",
        "geographic_scope": "India, including its maritime-adjacent national territory."
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — purchase payments",
        "human_subsystem": "Importing firms and financial intermediaries.",
        "natural_subsystem": "India’s associated agricultural land–water systems; ecological consequences of this financial connection are not established.",
        "geographic_scope": "India."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Malaysia — palm products",
        "human_subsystem": "Importing and processing businesses within a country that also produces palm oil.",
        "natural_subsystem": "Oil-palm agricultural landscapes, forests, soils, and freshwater systems; effects of Indonesian imports are unquantified.",
        "geographic_scope": "Malaysia. Its importance as a producer is independently identified in the retrieved literature. [T1:3]"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Malaysia — purchase payments",
        "human_subsystem": "Buyers and their financial intermediaries.",
        "natural_subsystem": "Agricultural and processing-related land–water systems; payment-related ecological effects are unassessed.",
        "geographic_scope": "Malaysia."
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Australia — environmental-project funding",
        "human_subsystem": "Australian government funding and implementing partnerships.",
        "natural_subsystem": "Australian terrestrial, freshwater, and coastal environments; source-side ecological effects are not evaluated in the project account.",
        "geographic_scope": "Australia, connected financially to the East Kalimantan project. [T1:W25]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India; Indonesia → Malaysia.",
        "description": "Palm-derived products. GAPKI reports declining shipments to India and increasing shipments to Malaysia in 2025, but the supplied summary provides no bilateral tonnages. [T1:W2]"
      },
      {
        "category": "capital",
        "direction": "Indian and Malaysian buyers → Indonesian sellers.",
        "description": "Commercial purchase payments associated with the documented trade. Bilateral amounts, payment routes, and eventual distribution among producers and workers are not supplied."
      },
      {
        "category": "capital",
        "direction": "Australian government funding → WIPO GREEN/Winrock-supported project → Indonesian implementation.",
        "description": "Support for palm-waste composting. The supplied account documents funding and implementation, not a national-scale financial flow or verified environmental return. [T1:W25]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian supplying farmers and workers**",
        "description": "Participate in production supporting these transactions; their destination-specific participation remains to be mapped."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian exporters and Indian and Malaysian buyers**",
        "description": "Arrange documented commodity transactions."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian technology and mill partners**",
        "description": "Supply equipment, feedstocks, and operational capacity for the waste-treatment pilot. [T1:W25]"
      },
      {
        "level": "governments / policymakers",
        "name": "**Australian government and Indonesian authorities**",
        "description": "Provide project funding or regulate production and implementation."
      },
      {
        "level": "organizations / NGOs",
        "name": "**WIPO GREEN and Winrock International**",
        "description": "Coordinate the documented project partnership. [T1:W25]"
      }
    ],
    "causes": {
      "economic": [
        "Import demand and export earnings sustain commodity exchange. The observed shipment changes establish changing trade, but do not isolate whether prices, demand, processing needs, or other factors caused each bilateral change. [T1:W2]"
      ],
      "political / institutional": [
        "Australian public support enables the environmental project. Indonesian sustainability requirements also shape supplier obligations, although their specific effects on neighboring markets require evaluation. [T1:W25] [T1:W20]"
      ],
      "technological / infrastructural": [
        "Existing processing capacity enables palm-product supply. For waste treatment, composting technology and coordination among mills, technology providers, and buyers enable implementation; commissioning problems demonstrate practical constraints. [T1:2] [T1:W25]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Adjacent-market sales contribute to export revenue, but their shares cannot be recovered from the supplied aggregate figures.",
        "**India and Malaysia:** Imports provide palm-product supplies; effects on consumer prices, food security, and domestic producers are not quantified.",
        "**Australia:** Project funding entails public expenditure; its amount and source-side benefits are not reported in the supplied summary. [T1:W2] [T1:W25]"
      ],
      "technological / infrastructural": [
        "**Indonesia:** The East Kalimantan pilot adds demonstrated waste-processing capacity. This is a project-level outcome, not evidence of sector-wide adoption. [T1:W25]"
      ],
      "hydrological": [
        "**Indonesia:** Production supplying adjacent markets can carry local water-pollution burdens, but destination-specific attribution is missing. The composting project seeks to improve waste handling; achieved water-quality benefits remain unverified. [T1:1] [T1:W25]"
      ],
      "climatic / atmospheric": [
        "**Indonesia:** Neighbor-bound products can embody land-use and production emissions; these require origin-specific accounting rather than allocation of all national emissions to exports.",
        "**Indonesia, with Australian-supported intervention:** Reduced effluent methane and avoided waste burning are intended benefits, not yet verified numerical outcomes. [T1:W5] [T1:W25]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — products and supply-chain information",
        "human_subsystem": "Exporters, refiners, mills, plantation companies, smallholders, and relevant authorities.",
        "natural_subsystem": "Oil-palm landscapes, forests, peatlands, biodiversity, soils, and water resources.",
        "geographic_scope": "Indonesia, with shipment-specific production origins to be established."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and sourcing requirements",
        "human_subsystem": "Sellers, producers, regulators, and certification or traceability participants.",
        "natural_subsystem": "Production landscapes whose management may respond to incentives and requirements.",
        "geographic_scope": "Indonesia."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm products",
        "human_subsystem": "Importers, food and industrial processors, and consumers.",
        "natural_subsystem": "Cropland, freshwater, and processing-related environments; effects unquantified.",
        "geographic_scope": "China."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — purchase payments",
        "human_subsystem": "Importing businesses and financial intermediaries.",
        "natural_subsystem": "Domestic agricultural and industrial land–water systems; financial-link effects unassessed.",
        "geographic_scope": "China."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm products",
        "human_subsystem": "Importers, processors, and consumers.",
        "natural_subsystem": "Agricultural land, freshwater, and environments relevant to processing and consumption.",
        "geographic_scope": "Pakistan."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — purchase payments",
        "human_subsystem": "Importing businesses and financial intermediaries.",
        "natural_subsystem": "Domestic land–water systems; consequences of this financial connection unquantified.",
        "geographic_scope": "Pakistan."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — products and required documentation",
        "human_subsystem": "Importers, manufacturers, consumers, and due-diligence authorities.",
        "natural_subsystem": "Agricultural ecosystems, freshwater, and industrial environments relevant to vegetable-oil supply and substitution.",
        "geographic_scope": "EU member states; member-state resolution would improve analysis."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments and regulatory requirements",
        "human_subsystem": "Purchasing firms, European institutions, and member-state regulators.",
        "natural_subsystem": "EU land–water systems and environmental interests addressed by regulation.",
        "geographic_scope": "EU member states and institutions."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Bangladesh — palm products",
        "human_subsystem": "Importers, processors, and consumers.",
        "natural_subsystem": "Agricultural and freshwater systems relevant to vegetable-oil supply and processing.",
        "geographic_scope": "Bangladesh."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Bangladesh — purchase payments",
        "human_subsystem": "Importing businesses and financial intermediaries.",
        "natural_subsystem": "Domestic land–water systems; payment-related ecological consequences unassessed.",
        "geographic_scope": "Bangladesh."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States — palm products",
        "human_subsystem": "Importers, manufacturers, and consumers.",
        "natural_subsystem": "Agricultural, freshwater, and processing-related environments relevant to oil use and substitution.",
        "geographic_scope": "United States."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States — payments and historically relevant policy signals",
        "human_subsystem": "Purchasing firms and policymakers influencing bioenergy demand.",
        "natural_subsystem": "Agricultural systems and environmental resources implicated in energy and land-use policy.",
        "geographic_scope": "United States. Historical bioenergy-policy links are described in the retrieved literature. [T1:4]"
      },
      {
        "role": "spillover",
        "system_scope": "candidate",
        "name": "Malaysia’s competing export-producing landscapes",
        "human_subsystem": "Malaysian smallholders, estates, mills, and exporters whose market opportunities could change when distant buyers alter Indonesian sourcing.",
        "natural_subsystem": "Oil-palm landscapes, remaining forests, and peatlands in Peninsular Malaysia and Malaysian Borneo.",
        "geographic_scope": "Malaysia, particularly export-producing landscapes in the peninsula, Sabah, and Sarawak.",
        "status": "Malaysia’s production role is established, but this particular competitive or land-use spillover is a **hypothesis to test**, not a demonstrated result. Malaysia is not being reclassified as a distant direct partner; a spillover role is specific to the interaction being examined. [T1:3]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, EU, Bangladesh, and United States.",
        "description": "Palm oil and palm-derived products. GAPKI reports increased shipments to China, Pakistan, and Bangladesh and decreased shipments to the EU and United States in 2025. Bilateral volumes are not supplied here. [T1:W2]"
      },
      {
        "category": "capital",
        "direction": "Distant importing businesses → Indonesian sellers.",
        "description": "Export purchase payments. Aggregate earnings are reported, but bilateral financial routes, investment responses, and income distribution are not established. [T1:W2]"
      },
      {
        "category": "information",
        "direction": "Distant-market price and sourcing changes → Malaysian producers and exporters.",
        "description": "Legality and deforestation-free sourcing requirements, and required geolocation and due-diligence information. The EUDR’s December 31, 2020 deforestation cutoff and documentation obligations are legal requirements, not evidence that every supplier already complies. [T1:W21] **Information Flow — Hypothesized Spillover** Potential changes in demand signals or competitive opportunities. The supplied evidence does not measure this transmission. **Embodied-impact accounting:** Land-use emissions and water footprints can be attributed to exported products. They are **not separate shipments of pollution**. In particular, a grey-water footprint is a calculated dilution requirement, not actual water transferred to the importer; much of the associated environmental burden remains in Indonesia. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian producers and workers; consumers in importing countries**",
        "description": "Influence production, labor supply, and consumption."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation groups, traders, refiners, importers, manufacturers, and biofuel businesses**",
        "description": "Organize sourcing, processing, payments, and supply-chain requirements. [T1:4]"
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian authorities, EU institutions, and other importing-country policymakers**",
        "description": "Shape trade, energy demand, legality, and sustainability requirements."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, certification bodies, research organizations, labor organizations, and rights or conservation NGOs**",
        "description": "Establish or scrutinize standards, generate evidence, and represent affected groups."
      },
      {
        "level": "non-human agents",
        "name": "**Oil palms**",
        "description": "Physiological responses mediate feedstock availability and production pressures; no cross-border movement of the plants themselves is implied."
      }
    ],
    "causes": {
      "economic": [
        "International food, industrial, and biofuel demand creates incentives for production and trade. Palm-oil prices are associated with plantation expansion and forest loss, although the reported relationships do not establish prices as the sole cause. [T1:4] [T1:W3]"
      ],
      "political / institutional": [
        "Historical foreign bioenergy policies stimulated demand, while newer rules impose sourcing restrictions and documentation requirements. These are different policy mechanisms and should be analyzed separately. [T1:1] [T1:4] [T1:W21]"
      ],
      "technological / infrastructural": [
        "Processing capacity enables exports of derivatives as well as crude oil. Traceability systems and geolocation capacity increasingly influence suppliers’ ability to meet regulated-market requirements. [T1:2] [T1:W21]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Distant sales contribute revenue and demand for production and processing, but aggregate export earnings do not reveal household benefits.",
        "**Receiving systems:** Imports provide food and industrial inputs; net consumer, producer, and compliance-cost effects require additional data.",
        "**Candidate Malaysian spillover system:** Changing sourcing could alter market opportunities, but the direction and magnitude are unmeasured."
      ],
      "ecological / biological": [
        "**Indonesia:** Export-linked production can connect distant consumption to forest loss, fragmentation, and biodiversity pressures. Destination-specific attribution requires spatially explicit sourcing information. [T1:1] [T1:W3]",
        "**Candidate Malaysian spillover system:** Additional habitat pressure would be possible if sourcing changes encouraged expansion there; this is not demonstrated by the supplied evidence."
      ],
      "cultural / social / demographic": [
        "**Indonesia:** Export-oriented expansion can support livelihoods while also creating unequal benefits, land conflict, and labor risks. Historical district-level gains and documented community or workplace harms must be evaluated together. [T1:W9] [T1:W11] [T1:W12]"
      ],
      "hydrological": [
        "**Indonesia:** Water scarcity and pollution burdens associated with production may be attributed to distant consumption through footprint analysis.",
        "**Receiving systems:** Reduced domestic water use or land pressure cannot simply be assumed; these depend on what imported palm oil replaces. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia and the wider climate system:** Land conversion and peat-related emissions can erode intended climate benefits of imported biofuel feedstocks.",
        "**Biofuel-consuming systems:** The Jambi life-cycle results caution against assuming all palm biodiesel reduces emissions; outcomes depend on previous land cover, soils, plantation age, and management. [T1:W5]"
      ],
      "political / institutional": [
        "**Indonesia and EU:** Due-diligence requirements increase documentation and accountability obligations, but their conservation and equity outcomes require evaluation. [T1:W20] [T1:W21]",
        "**Indonesia:** Certification effectiveness is intervention- and period-specific. An earlier RSPO study estimated reduced deforestation within participating properties, whereas a later study found no detectable additional forest protection from corporate commitments during 2018–2020. These are not equivalent interventions or evaluation periods. [T1:W16] [T1:W17]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Adjacent and distant demand can reinforce Indonesian production incentives, while domestic biodiesel adds demand for the same feedstock. These connections can strengthen within-Indonesia investment, input use, and land-use pressures. The literature supports the demand–production mechanism and price associations, but does not isolate a single causal contribution for every market. [T1:1] [T1:4] [T1:W3]",
    "**Spatial tradeoffs:** Importing systems obtain palm products while many habitat, water, labor, and land-rights consequences occur in Indonesia. Indonesia also gains income and employment, so this is not simply a division between foreign benefits and domestic losses: benefits and burdens vary considerably among Indonesian districts, workers, and forest-dependent communities. [T1:W9] [T1:W10] [T1:W11]",
    "**Displacement:** Certification can change where clearing occurs rather than uniformly reducing it. The reviewed Kalimantan research reports counteracting positive and negative effects outside certified supply bases, with an insignificant overall net deforestation effect. At the national boundary used here, those domestic changes remain intracoupling, even where an international sustainability intervention helped initiate them. Changes in export destinations alone do not prove displacement caused by EU restrictions. [T1:5] [T1:W2]",
    "**Feedback loops:** Export-levy receipts help finance domestic biodiesel incentives, while greater domestic use can reduce export availability and potentially the receipts supporting those incentives. Fiscal simulations identify funding shortfalls under some scenarios, not an inevitable outcome of every mandate increase. This links domestic demand to adjacent and distant commodity and capital flows. [T1:W24]"
  ],
  "research_gaps": [
    "**Finalize the research boundary and indicators.** Which years, provinces, production systems, and sustainability outcomes are priorities? Distinguish crude oil from derivatives, domestic from exported consumption, and economic performance from labor, rights, biodiversity, water, and climate outcomes.",
    "**Trace products to both production origins and final uses.** Link farms, concessions, mills, refineries, exporters, and destinations. Check whether an importing location represents final consumption, processing, or onward trade rather than assuming these are equivalent.",
    "**Strengthen causal attribution.** Separate effects of foreign demand, prices, domestic biodiesel, regulation, and local land availability. Distinguish historical deforestation exposure from annual clearing, and compliance with a commitment from additional protection beyond a counterfactual. [T1:W1] [T1:W17]",
    "**Measure distribution, not just aggregate revenue.** Track income, wages, land access, unpaid work, occupational safety, and decision-making by gender, tenure, and producer type. Independent smallholders’ limited information and benefits from zero-deforestation commitments deserve particular attention. [T1:W18]",
    "**Test environmental and spillover pathways directly.** Combine life-cycle emissions, basin-level water assessment, and forest monitoring with destination-specific sourcing. Investigate the proposed Malaysian competitive spillover rather than presenting it as established. Any smoke analysis should use source attribution and atmospheric modeling—not assign all Indonesian fires to palm oil. [T1:W6]",
    "**Evaluate flow-based governance.** Coordinate Indonesian enforcement with buyer due diligence, affordable traceability, smallholder support, and monitoring outside participating supply bases. Test whether agronomic improvements and restoration reduce total pressure rather than assuming productivity gains automatically prevent expansion. [T1:5] [T1:W8] [T1:W14] [T1:W20]"
  ],
  "evidence_coverage_note": "**Well-supported processes:** Indonesian forest conversion and environmental pressures are supported by multiple sources, although their definitions and periods differ. Forest impacts are documented in the retrieved analysis and satellite study; water pressures appear in footprint and watershed-model research. Welfare studies independently show that economic gains coexist with heterogeneous social outcomes. [T1:1] [T1:W3] [T1:W7] [T1:W9] [T1:W10]\n\n**Direct but source-limited connections:** The selected 2025 commodity links rely principally on GAPKI’s industry estimates; Trase provides additional context for different years and product scopes. The Australian funding connection rests on a project account, not an independent impact evaluation. The broad regional passage does not establish additional country-pair flows by itself. [T1:W2] [T1:W1] [T1:W25] [T1:7]\n\n**Important limits:** Watershed simulations, plantation experiments, rights investigations, and certification evaluations are informative within their respective locations, methods, and periods—not uniform national estimates. Official ISPO and EUDR documents establish obligations, not achieved sustainability improvements. [T1:W7] [T1:W8] [T1:W11] [T1:W12] [T1:W16] [T1:W17] [T1:W20] [T1:W21]\n\n**Inferred without direct source support:** Importer-side natural-subsystem descriptions and the proposed Malaysian competitive spillover are analytical inferences, not demonstrated effects. Reverse commercial payments are implied by trade, but their bilateral routes and distribution are unreported. The supplied evidence does not quantify how much Indonesian forest loss, pollution, or welfare change is attributable to each destination.",
  "raw_text": "## 1. Coupling Classification\n\nFollowing Liu et al. (2013) and Liu (2017), this is a **provisional national-scale assessment**, with Indonesia as the focal coupled human and natural system (CHANS). The historical studies, recent trade statistics, and policy documents supplied describe different periods and should not be treated as one contemporaneous dataset.\n\n- **Intracoupling:** Plantation establishment, farming, processing, domestic consumption, employment, and interactions with forests, peatlands, soils, and waterways occur within Indonesia. Domestic food and biodiesel demand must be analyzed alongside exports—not all production impacts can be attributed to foreign consumption. [T1:W2]\n- **Pericoupling:** Actual palm-product shipments connect Indonesia with **India and Malaysia**. Under the supplied country-adjacency classification, India is adjacent through a maritime boundary; its imports therefore count as pericoupling at this scale, despite potentially long shipping routes. Australian funding for an Indonesian palm-waste project provides an additional, smaller pericoupled connection. [T1:W2] [T1:W25]\n- **Telecoupling:** Exports connect Indonesia with distant markets, including **China, Pakistan, the European Union, Bangladesh, and the United States**. Reverse payments and exchanges of sourcing requirements connect these systems in the opposite direction. The principal telecoupling category is **trade**. [T1:W2]\n\n**Economic context:** GAPKI reports 2025 exports of **32.343 million tonnes across several palm-derived product categories**, earning **US$35.87 billion**. These industry estimates include adjacent and distant destinations; they are neither crude-palm-oil-only figures nor measures of sustainability performance. [T1:W2]\n\n## 2. Intracoupling Analysis — Within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia**\n- **Human subsystem:** Independent and company-linked smallholders, plantation companies, workers, Indigenous communities, mills, refineries, biodiesel producers, domestic consumers, and national and subnational authorities.\n- **Natural subsystem:** Oil-palm agroecosystems, remaining tropical forests, peatlands, mineral soils, biodiversity, groundwater, and river basins.\n- **Geographic scope:** Indonesia nationally, with important production landscapes in Sumatra and Kalimantan and additional development and impact concerns in Indonesian Papua. [T1:2] [T1:W7]\n\nAt this national boundary, movements between Indonesian provinces remain **intracoupling**. They would become pericoupling or telecoupling only under a consistently redefined subnational system boundary.\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesian plantations → domestic mills → refineries, domestic users, and export terminals.\n- **Description:** Fresh fruit bunches, crude palm oil, kernel products, and processed derivatives. The domestic segments of export supply chains remain within-system flows. [T1:2] [T1:W2]\n\n**Matter Flow**\n- **Direction:** Plantation and processing activities → Indonesian soils and waterways.\n- **Description:** Nutrients, sediment, and waste streams. Their magnitude depends on location and management; the Kais watershed study models increased runoff, nutrient loading, and sediment following plantation development. [T1:W7]\n\n**Energy Flow**\n- **Direction:** Domestic palm-based bioenergy producers → Indonesian fuel users.\n- **Description:** Energy supplied through biodiesel. Domestic biodiesel demand is an important use of Indonesian palm oil and interacts with export availability. [T1:W2] [T1:W24]\n\n**Capital Flow**\n- **Direction:** Domestic buyers and exporters → producers, workers, households, and public funds → domestic spending and investment.\n- **Description:** Product payments, wages, agricultural returns, public revenues, and biodiesel incentives. The distribution of export income among these recipients requires separate measurement. [T1:W9] [T1:W24]\n\n**Information Flow**\n- **Direction:** Researchers and extension providers → farmers; producers and processors → domestic certification and oversight institutions.\n- **Description:** Agronomic recommendations, production information, and required sustainability documentation. Improved agronomy has been tested experimentally, while ISPO establishes information and oversight requirements. [T1:W14] [T1:W20]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders, workers, Indigenous residents, and domestic consumers:** Make production, labor, consumption, and land-use decisions; experience benefits and costs differently.\n- [Firms / traders / corporations] **Plantation companies, mills, refiners, traders, and biodiesel producers:** Organize production, processing, purchasing, and investment.\n- [Governments / policymakers] **National and subnational authorities:** Shape licensing, land tenure, environmental protection, labor enforcement, certification, and biofuel incentives.\n- [Organizations / NGOs] **Farmer organizations, researchers, certification bodies, and civil-society organizations:** Provide knowledge, representation, monitoring, and scrutiny.\n- [Non-human agents] **Oil palms:** Growth, fruit production, and nutrient uptake biologically mediate yields and resource demands; their role is not merely that of a traded resource. [T1:W14]\n\n### 2.4 Causes\n\n**Economic**\n- Domestic food, industrial, and biodiesel demand, together with agricultural profitability, incentivize production. Smallholder productivity improvements can also increase profits on existing land. [T1:W2] [T1:W14]\n\n**Political / Institutional**\n- Land allocation, recognition of customary rights, enforcement, biodiesel incentives, and sustainability requirements shape production decisions and their consequences. ISPO’s 2025 revision expands certification obligations across the value chain. [T1:W11] [T1:W20] [T1:W24]\n\n**Technological / Infrastructural**\n- Milling and refining capacity, access to agronomic advice, and management practices affect the ability to produce and process palm oil. [T1:2] [T1:W14]\n\n**Cultural / Social / Demographic**\n- Existing livelihood strategies and dependence on forests influence whether communities adopt, benefit from, or contest plantation development. [T1:W10] [T1:W11]\n\n**Hydrological**\n- Water availability, seasonal scarcity, and peat drainage condition environmental risks. Peat rewetting is consequently an important fire-prevention intervention, although modeled restoration benefits should not be mistaken for completed outcomes. [T1:1] [T1:W6]\n\n**Geological / Geomorphological**\n- Peat versus mineral soils strongly influence the greenhouse-gas consequences of cultivation. [T1:W5]\n\n### 2.5 Effects\n\nAll effects below apply within the **Indonesian focal system**.\n\n**Economic**\n- Producing districts can gain agricultural employment, household expenditure growth, poverty reduction, and public revenues. These gains are documented for particular historical periods, not guaranteed for every plantation or household. [T1:W9]\n- Improved agronomy increased profits by approximately 20% across the smallholder fields studied, demonstrating a potential alternative to increasing output solely through expansion. Avoided deforestation was not directly measured. [T1:W14]\n\n**Ecological / Biological**\n- A satellite-based study found that approximately **3.09 million hectares of primary forest lost during 2001–2019 ultimately became oil-palm plantations**. This is not an estimate of all Indonesian deforestation being caused by palm oil. [T1:W3]\n- Restoration within existing plantations can improve biodiversity and ecosystem functioning: a Sumatra tree-island experiment found improvements without a statistically significant yield reduction at the broader scale assessed. This does not substitute for protecting intact forests. [T1:W8]\n\n**Cultural / Social / Demographic**\n- Welfare effects are heterogeneous: market-integrated Kalimantan villages generally performed better than comparable villages without plantation development, while remote, forest-dependent villages experienced worse outcomes. [T1:W10]\n- Investigated communities and workplaces experienced customary-land losses, inadequate consultation, labor abuses, and gendered burdens. These reports establish harms in the studied cases, not their current nationwide prevalence. [T1:W11] [T1:W12]\n\n**Hydrological**\n- In the Kais River watershed, simulations estimated a **21% increase in surface runoff** and a **144% increase in total phosphorus** following plantation development. These are watershed-model results, not national measurements. [T1:W7]\n\n**Climatic / Atmospheric**\n- Forest conversion and peat cultivation can undermine claimed biofuel climate benefits. In the studied Indonesian production systems, first-rotation biodiesel did not deliver greenhouse-gas savings relative to fossil diesel when the full production cycle and forest conversion were included. [T1:W5]\n- Fire creates additional health and climate costs, but national fire losses cannot be attributed entirely to oil palm. [T1:W6]\n\n**Geological / Geomorphological**\n- Land-cover change can increase erosion and sediment delivery. The Kais watershed simulations estimated a 16.9% increase in sediment yield. [T1:W7]\n\n**Technological / Infrastructural**\n- Waste-treatment innovation is being tested. An East Kalimantan pilot processes mill effluent and empty fruit bunches into compost; installation and initial operation are documented, but numerical emissions savings remain under assessment. [T1:W25]\n\n## 3. Pericoupling Analysis — Adjacent Systems\n\n### 3.1 Systems Identification\n\nThe documented connections here are Indonesia–India and Indonesia–Malaysia product shipments, plus Australian project funding. Reverse commercial payments should be traced separately rather than assigned invented bilateral amounts. [T1:W2] [T1:W25]\n\n**Sending System (adjacent): Indonesia — palm products**\n- **Human subsystem:** Producers, mills, processors, and exporters supplying adjacent markets.\n- **Natural subsystem:** Production landscapes, forests, peatlands, soils, and watersheds.\n- **Geographic scope:** Indonesia; specific shipment origins require tracing.\n\n**Receiving System (adjacent): Indonesia — payments and project funding**\n- **Human subsystem:** Exporting firms, supplying producers, and waste-treatment project partners.\n- **Natural subsystem:** Palm-production landscapes and the environments potentially affected by waste treatment.\n- **Geographic scope:** Indonesia nationally; the documented pilot is in East Kalimantan.\n\n**Receiving System (adjacent): India — palm products**\n- **Human subsystem:** Palm-product importers, processors, and consumers.\n- **Natural subsystem:** Cropland and freshwater systems relevant to vegetable-oil production and processing; importer-side changes are unquantified.\n- **Geographic scope:** India, including its maritime-adjacent national territory.\n\n**Sending System (adjacent): India — purchase payments**\n- **Human subsystem:** Importing firms and financial intermediaries.\n- **Natural subsystem:** India’s associated agricultural land–water systems; ecological consequences of this financial connection are not established.\n- **Geographic scope:** India.\n\n**Receiving System (adjacent): Malaysia — palm products**\n- **Human subsystem:** Importing and processing businesses within a country that also produces palm oil.\n- **Natural subsystem:** Oil-palm agricultural landscapes, forests, soils, and freshwater systems; effects of Indonesian imports are unquantified.\n- **Geographic scope:** Malaysia. Its importance as a producer is independently identified in the retrieved literature. [T1:3]\n\n**Sending System (adjacent): Malaysia — purchase payments**\n- **Human subsystem:** Buyers and their financial intermediaries.\n- **Natural subsystem:** Agricultural and processing-related land–water systems; payment-related ecological effects are unassessed.\n- **Geographic scope:** Malaysia.\n\n**Sending System (adjacent): Australia — environmental-project funding**\n- **Human subsystem:** Australian government funding and implementing partnerships.\n- **Natural subsystem:** Australian terrestrial, freshwater, and coastal environments; source-side ecological effects are not evaluated in the project account.\n- **Geographic scope:** Australia, connected financially to the East Kalimantan project. [T1:W25]\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India; Indonesia → Malaysia.\n- **Description:** Palm-derived products. GAPKI reports declining shipments to India and increasing shipments to Malaysia in 2025, but the supplied summary provides no bilateral tonnages. [T1:W2]\n\n**Capital Flow**\n- **Direction:** Indian and Malaysian buyers → Indonesian sellers.\n- **Description:** Commercial purchase payments associated with the documented trade. Bilateral amounts, payment routes, and eventual distribution among producers and workers are not supplied.\n\n**Capital Flow**\n- **Direction:** Australian government funding → WIPO GREEN/Winrock-supported project → Indonesian implementation.\n- **Description:** Support for palm-waste composting. The supplied account documents funding and implementation, not a national-scale financial flow or verified environmental return. [T1:W25]\n\n### 3.3 Agents\n\n- [Individuals / households] **Indonesian supplying farmers and workers:** Participate in production supporting these transactions; their destination-specific participation remains to be mapped.\n- [Firms / traders / corporations] **Indonesian exporters and Indian and Malaysian buyers:** Arrange documented commodity transactions.\n- [Firms / traders / corporations] **Indonesian technology and mill partners:** Supply equipment, feedstocks, and operational capacity for the waste-treatment pilot. [T1:W25]\n- [Governments / policymakers] **Australian government and Indonesian authorities:** Provide project funding or regulate production and implementation.\n- [Organizations / NGOs] **WIPO GREEN and Winrock International:** Coordinate the documented project partnership. [T1:W25]\n\n### 3.4 Causes\n\n**Economic**\n- Import demand and export earnings sustain commodity exchange. The observed shipment changes establish changing trade, but do not isolate whether prices, demand, processing needs, or other factors caused each bilateral change. [T1:W2]\n\n**Political / Institutional**\n- Australian public support enables the environmental project. Indonesian sustainability requirements also shape supplier obligations, although their specific effects on neighboring markets require evaluation. [T1:W25] [T1:W20]\n\n**Technological / Infrastructural**\n- Existing processing capacity enables palm-product supply. For waste treatment, composting technology and coordination among mills, technology providers, and buyers enable implementation; commissioning problems demonstrate practical constraints. [T1:2] [T1:W25]\n\n### 3.5 Effects\n\n**Economic**\n- **Indonesia:** Adjacent-market sales contribute to export revenue, but their shares cannot be recovered from the supplied aggregate figures.\n- **India and Malaysia:** Imports provide palm-product supplies; effects on consumer prices, food security, and domestic producers are not quantified.\n- **Australia:** Project funding entails public expenditure; its amount and source-side benefits are not reported in the supplied summary. [T1:W2] [T1:W25]\n\n**Technological / Infrastructural**\n- **Indonesia:** The East Kalimantan pilot adds demonstrated waste-processing capacity. This is a project-level outcome, not evidence of sector-wide adoption. [T1:W25]\n\n**Hydrological**\n- **Indonesia:** Production supplying adjacent markets can carry local water-pollution burdens, but destination-specific attribution is missing. The composting project seeks to improve waste handling; achieved water-quality benefits remain unverified. [T1:1] [T1:W25]\n\n**Climatic / Atmospheric**\n- **Indonesia:** Neighbor-bound products can embody land-use and production emissions; these require origin-specific accounting rather than allocation of all national emissions to exports.\n- **Indonesia, with Australian-supported intervention:** Reduced effluent methane and avoided waste burning are intended benefits, not yet verified numerical outcomes. [T1:W5] [T1:W25]\n\n## 4. Telecoupling Analysis — Distant Systems\n\n### 4.1 Systems Identification\n\nThe following importer-side natural subsystems identify what a complete CHANS analysis should examine. The supplied evidence does **not** quantify environmental changes within these importing systems.\n\n**Sending System (distant): Indonesia — products and supply-chain information**\n- **Human subsystem:** Exporters, refiners, mills, plantation companies, smallholders, and relevant authorities.\n- **Natural subsystem:** Oil-palm landscapes, forests, peatlands, biodiversity, soils, and water resources.\n- **Geographic scope:** Indonesia, with shipment-specific production origins to be established.\n\n**Receiving System (distant): Indonesia — payments and sourcing requirements**\n- **Human subsystem:** Sellers, producers, regulators, and certification or traceability participants.\n- **Natural subsystem:** Production landscapes whose management may respond to incentives and requirements.\n- **Geographic scope:** Indonesia.\n\n**Receiving System (distant): China — palm products**\n- **Human subsystem:** Importers, food and industrial processors, and consumers.\n- **Natural subsystem:** Cropland, freshwater, and processing-related environments; effects unquantified.\n- **Geographic scope:** China.\n\n**Sending System (distant): China — purchase payments**\n- **Human subsystem:** Importing businesses and financial intermediaries.\n- **Natural subsystem:** Domestic agricultural and industrial land–water systems; financial-link effects unassessed.\n- **Geographic scope:** China.\n\n**Receiving System (distant): Pakistan — palm products**\n- **Human subsystem:** Importers, processors, and consumers.\n- **Natural subsystem:** Agricultural land, freshwater, and environments relevant to processing and consumption.\n- **Geographic scope:** Pakistan.\n\n**Sending System (distant): Pakistan — purchase payments**\n- **Human subsystem:** Importing businesses and financial intermediaries.\n- **Natural subsystem:** Domestic land–water systems; consequences of this financial connection unquantified.\n- **Geographic scope:** Pakistan.\n\n**Receiving System (distant): European Union — products and required documentation**\n- **Human subsystem:** Importers, manufacturers, consumers, and due-diligence authorities.\n- **Natural subsystem:** Agricultural ecosystems, freshwater, and industrial environments relevant to vegetable-oil supply and substitution.\n- **Geographic scope:** EU member states; member-state resolution would improve analysis.\n\n**Sending System (distant): European Union — payments and regulatory requirements**\n- **Human subsystem:** Purchasing firms, European institutions, and member-state regulators.\n- **Natural subsystem:** EU land–water systems and environmental interests addressed by regulation.\n- **Geographic scope:** EU member states and institutions.\n\n**Receiving System (distant): Bangladesh — palm products**\n- **Human subsystem:** Importers, processors, and consumers.\n- **Natural subsystem:** Agricultural and freshwater systems relevant to vegetable-oil supply and processing.\n- **Geographic scope:** Bangladesh.\n\n**Sending System (distant): Bangladesh — purchase payments**\n- **Human subsystem:** Importing businesses and financial intermediaries.\n- **Natural subsystem:** Domestic land–water systems; payment-related ecological consequences unassessed.\n- **Geographic scope:** Bangladesh.\n\n**Receiving System (distant): United States — palm products**\n- **Human subsystem:** Importers, manufacturers, and consumers.\n- **Natural subsystem:** Agricultural, freshwater, and processing-related environments relevant to oil use and substitution.\n- **Geographic scope:** United States.\n\n**Sending System (distant): United States — payments and historically relevant policy signals**\n- **Human subsystem:** Purchasing firms and policymakers influencing bioenergy demand.\n- **Natural subsystem:** Agricultural systems and environmental resources implicated in energy and land-use policy.\n- **Geographic scope:** United States. Historical bioenergy-policy links are described in the retrieved literature. [T1:4]\n\n**Spillover System — Candidate: Malaysia’s competing export-producing landscapes**\n- **Human subsystem:** Malaysian smallholders, estates, mills, and exporters whose market opportunities could change when distant buyers alter Indonesian sourcing.\n- **Natural subsystem:** Oil-palm landscapes, remaining forests, and peatlands in Peninsular Malaysia and Malaysian Borneo.\n- **Geographic scope:** Malaysia, particularly export-producing landscapes in the peninsula, Sabah, and Sarawak.\n- **Status:** Malaysia’s production role is established, but this particular competitive or land-use spillover is a **hypothesis to test**, not a demonstrated result. Malaysia is not being reclassified as a distant direct partner; a spillover role is specific to the interaction being examined. [T1:3]\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, EU, Bangladesh, and United States.\n- **Description:** Palm oil and palm-derived products. GAPKI reports increased shipments to China, Pakistan, and Bangladesh and decreased shipments to the EU and United States in 2025. Bilateral volumes are not supplied here. [T1:W2]\n\n**Capital Flow**\n- **Direction:** Distant importing businesses → Indonesian sellers.\n- **Description:** Export purchase payments. Aggregate earnings are reported, but bilateral financial routes, investment responses, and income distribution are not established. [T1:W2]\n\n**Information Flow**\n- **Direction:** EU regulators and buyers → Indonesian suppliers; Indonesian suppliers → EU buyers and authorities.\n- **Description:** Legality and deforestation-free sourcing requirements, and required geolocation and due-diligence information. The EUDR’s December 31, 2020 deforestation cutoff and documentation obligations are legal requirements, not evidence that every supplier already complies. [T1:W21]\n\n**Information Flow — Hypothesized Spillover**\n- **Direction:** Distant-market price and sourcing changes → Malaysian producers and exporters.\n- **Description:** Potential changes in demand signals or competitive opportunities. The supplied evidence does not measure this transmission.\n\n**Embodied-impact accounting:** Land-use emissions and water footprints can be attributed to exported products. They are **not separate shipments of pollution**. In particular, a grey-water footprint is a calculated dilution requirement, not actual water transferred to the importer; much of the associated environmental burden remains in Indonesia. [T1:1] [T1:4]\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian producers and workers; consumers in importing countries:** Influence production, labor supply, and consumption.\n- [Firms / traders / corporations] **Plantation groups, traders, refiners, importers, manufacturers, and biofuel businesses:** Organize sourcing, processing, payments, and supply-chain requirements. [T1:4]\n- [Governments / policymakers] **Indonesian authorities, EU institutions, and other importing-country policymakers:** Shape trade, energy demand, legality, and sustainability requirements.\n- [Organizations / NGOs] **RSPO, certification bodies, research organizations, labor organizations, and rights or conservation NGOs:** Establish or scrutinize standards, generate evidence, and represent affected groups.\n- [Non-human agents] **Oil palms:** Physiological responses mediate feedstock availability and production pressures; no cross-border movement of the plants themselves is implied.\n\n### 4.4 Causes\n\n**Economic**\n- International food, industrial, and biofuel demand creates incentives for production and trade. Palm-oil prices are associated with plantation expansion and forest loss, although the reported relationships do not establish prices as the sole cause. [T1:4] [T1:W3]\n\n**Political / Institutional**\n- Historical foreign bioenergy policies stimulated demand, while newer rules impose sourcing restrictions and documentation requirements. These are different policy mechanisms and should be analyzed separately. [T1:1] [T1:4] [T1:W21]\n\n**Technological / Infrastructural**\n- Processing capacity enables exports of derivatives as well as crude oil. Traceability systems and geolocation capacity increasingly influence suppliers’ ability to meet regulated-market requirements. [T1:2] [T1:W21]\n\n### 4.5 Effects\n\nNational production impacts cannot be assigned wholly to distant exports—or to any individual destination—without tracing product origins and end uses.\n\n**Economic**\n- **Indonesia:** Distant sales contribute revenue and demand for production and processing, but aggregate export earnings do not reveal household benefits.\n- **Receiving systems:** Imports provide food and industrial inputs; net consumer, producer, and compliance-cost effects require additional data.\n- **Candidate Malaysian spillover system:** Changing sourcing could alter market opportunities, but the direction and magnitude are unmeasured.\n\n**Ecological / Biological**\n- **Indonesia:** Export-linked production can connect distant consumption to forest loss, fragmentation, and biodiversity pressures. Destination-specific attribution requires spatially explicit sourcing information. [T1:1] [T1:W3]\n- **Candidate Malaysian spillover system:** Additional habitat pressure would be possible if sourcing changes encouraged expansion there; this is not demonstrated by the supplied evidence.\n\n**Cultural / Social / Demographic**\n- **Indonesia:** Export-oriented expansion can support livelihoods while also creating unequal benefits, land conflict, and labor risks. Historical district-level gains and documented community or workplace harms must be evaluated together. [T1:W9] [T1:W11] [T1:W12]\n\n**Hydrological**\n- **Indonesia:** Water scarcity and pollution burdens associated with production may be attributed to distant consumption through footprint analysis.\n- **Receiving systems:** Reduced domestic water use or land pressure cannot simply be assumed; these depend on what imported palm oil replaces. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia and the wider climate system:** Land conversion and peat-related emissions can erode intended climate benefits of imported biofuel feedstocks.\n- **Biofuel-consuming systems:** The Jambi life-cycle results caution against assuming all palm biodiesel reduces emissions; outcomes depend on previous land cover, soils, plantation age, and management. [T1:W5]\n\n**Political / Institutional**\n- **Indonesia and EU:** Due-diligence requirements increase documentation and accountability obligations, but their conservation and equity outcomes require evaluation. [T1:W20] [T1:W21]\n- **Indonesia:** Certification effectiveness is intervention- and period-specific. An earlier RSPO study estimated reduced deforestation within participating properties, whereas a later study found no detectable additional forest protection from corporate commitments during 2018–2020. These are not equivalent interventions or evaluation periods. [T1:W16] [T1:W17]\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Adjacent and distant demand can reinforce Indonesian production incentives, while domestic biodiesel adds demand for the same feedstock. These connections can strengthen within-Indonesia investment, input use, and land-use pressures. The literature supports the demand–production mechanism and price associations, but does not isolate a single causal contribution for every market. [T1:1] [T1:4] [T1:W3]\n\n- **Spatial tradeoffs:** Importing systems obtain palm products while many habitat, water, labor, and land-rights consequences occur in Indonesia. Indonesia also gains income and employment, so this is not simply a division between foreign benefits and domestic losses: benefits and burdens vary considerably among Indonesian districts, workers, and forest-dependent communities. [T1:W9] [T1:W10] [T1:W11]\n\n- **Displacement:** Certification can change where clearing occurs rather than uniformly reducing it. The reviewed Kalimantan research reports counteracting positive and negative effects outside certified supply bases, with an insignificant overall net deforestation effect. At the national boundary used here, those domestic changes remain intracoupling, even where an international sustainability intervention helped initiate them. Changes in export destinations alone do not prove displacement caused by EU restrictions. [T1:5] [T1:W2]\n\n- **Feedback loops:** Export-levy receipts help finance domestic biodiesel incentives, while greater domestic use can reduce export availability and potentially the receipts supporting those incentives. Fiscal simulations identify funding shortfalls under some scenarios, not an inevitable outcome of every mandate increase. This links domestic demand to adjacent and distant commodity and capital flows. [T1:W24]\n\n## 6. Research Gaps and Suggestions\n\n1. **Finalize the research boundary and indicators.** Which years, provinces, production systems, and sustainability outcomes are priorities? Distinguish crude oil from derivatives, domestic from exported consumption, and economic performance from labor, rights, biodiversity, water, and climate outcomes.\n\n2. **Trace products to both production origins and final uses.** Link farms, concessions, mills, refineries, exporters, and destinations. Check whether an importing location represents final consumption, processing, or onward trade rather than assuming these are equivalent.\n\n3. **Strengthen causal attribution.** Separate effects of foreign demand, prices, domestic biodiesel, regulation, and local land availability. Distinguish historical deforestation exposure from annual clearing, and compliance with a commitment from additional protection beyond a counterfactual. [T1:W1] [T1:W17]\n\n4. **Measure distribution, not just aggregate revenue.** Track income, wages, land access, unpaid work, occupational safety, and decision-making by gender, tenure, and producer type. Independent smallholders’ limited information and benefits from zero-deforestation commitments deserve particular attention. [T1:W18]\n\n5. **Test environmental and spillover pathways directly.** Combine life-cycle emissions, basin-level water assessment, and forest monitoring with destination-specific sourcing. Investigate the proposed Malaysian competitive spillover rather than presenting it as established. Any smoke analysis should use source attribution and atmospheric modeling—not assign all Indonesian fires to palm oil. [T1:W6]\n\n6. **Evaluate flow-based governance.** Coordinate Indonesian enforcement with buyer due diligence, affordable traceability, smallholder support, and monitoring outside participating supply bases. Test whether agronomic improvements and restoration reduce total pressure rather than assuming productivity gains automatically prevent expansion. [T1:5] [T1:W8] [T1:W14] [T1:W20]\n\n## 7. Evidence Coverage\n\n**Well-supported processes:** Indonesian forest conversion and environmental pressures are supported by multiple sources, although their definitions and periods differ. Forest impacts are documented in the retrieved analysis and satellite study; water pressures appear in footprint and watershed-model research. Welfare studies independently show that economic gains coexist with heterogeneous social outcomes. [T1:1] [T1:W3] [T1:W7] [T1:W9] [T1:W10]\n\n**Direct but source-limited connections:** The selected 2025 commodity links rely principally on GAPKI’s industry estimates; Trase provides additional context for different years and product scopes. The Australian funding connection rests on a project account, not an independent impact evaluation. The broad regional passage does not establish additional country-pair flows by itself. [T1:W2] [T1:W1] [T1:W25] [T1:7]\n\n**Important limits:** Watershed simulations, plantation experiments, rights investigations, and certification evaluations are informative within their respective locations, methods, and periods—not uniform national estimates. Official ISPO and EUDR documents establish obligations, not achieved sustainability improvements. [T1:W7] [T1:W8] [T1:W11] [T1:W12] [T1:W16] [T1:W17] [T1:W20] [T1:W21]\n\n**Inferred without direct source support:** Importer-side natural-subsystem descriptions and the proposed Malaysian competitive spillover are analytical inferences, not demonstrated effects. Reverse commercial payments are implied by trade, but their bilateral routes and distribution are unreported. The supplied evidence does not quantify how much Indonesian forest loss, pollution, or welfare change is attributable to each destination.",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ Malaysia (MYS): PERICOUPLED; Indonesia (IDN) ↔ Australia (AUS) (at sea): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ Bangladesh (BGD): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
    "core_subnational_regions": "Jambi, Kalimantan Timur",
    "note": "LLM classification is consistent with the coupling database."
  },
  "map_data": {
    "focal_country": "IDN",
    "adm1_region": null,
    "mentioned_adm1_regions": [
      "IDN023"
    ],
    "receiving_countries": [
      "IND",
      "MYS",
      "CHN",
      "PAK",
      "BGD",
      "USA",
      "AUS"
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
        "target": "BGD",
        "direction": "Indonesia → Bangladesh",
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
        "source": "BGD",
        "target": "IDN",
        "direction": "Bangladesh → Indonesia",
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
        "source": "AUS",
        "target": "IDN",
        "direction": "Australia → Indonesia",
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
      }
    ]
  }
}
```
