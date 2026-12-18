# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "Following Liu et al. (2013) and Liu (2017), the key question is **how demand, production, and governance connect places—and where the resulting sustainability benefits and costs occur**.\n\n**Working boundary:** Indonesia is the focal national coupled human and natural system (CHANS). This is a preliminary assessment: the supplied evidence covers different periods, products, and locations, rather than one consistent national accounting year.\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, employment, environmental change, and domestic reinvestment occur within Indonesia. Domestic demand is important: Trase estimates that it accounted for 53% of 2024 production and 67% of assessed historical deforestation exposure—not 67% of that year’s new clearing. [T1:W1]\n- **Pericoupling:** Indonesia exports palm products to adjacent India and Malaysia. Indonesian fire emissions also reach Malaysia and Singapore, although the available regional fire study does not isolate the share attributable to oil palm, much less exports. [T1:W2] [T1:W7]\n- **Telecoupling:** Exports connect Indonesia with distant markets including China, Pakistan, Bangladesh, the European Union, and the United States. Payments, market signals, and sustainability requirements connect these markets back to Indonesian producers. [T1:W2] [T1:4]\n\n**Boundary clarification:** Under the supplied maritime-adjacency definition, **Indonesia–India trade is pericoupling**, even though the retrieved telecoupling summary groups India with distant importers. Classification must follow the study’s explicit spatial boundaries, not simply whether trade is international. [T1:4]\n\n**Relevant telecoupling category:** Primarily **trade**. Embodied pollution is an attribute of commodity production and consumption accounting; it is not, by itself, evidence of physical **waste transfer**.\n\n---",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia",
        "human_subsystem": "Independent and tied smallholders, plantation companies, state-owned estates, workers, Indigenous and other local communities, mills, refiners, domestic consumers, biofuel producers, and national/subnational governments.",
        "natural_subsystem": "Oil palm plantations, remaining tropical forests, peatlands, biodiversity, soils, rivers, groundwater, and airsheds.",
        "geographic_scope": "Indonesia nationally, with major production landscapes in Sumatra and Kalimantan and expanding production frontiers in the Papua region. [T1:2] [T1:W19]",
        "description": "At this boundary, even long-distance movements between Indonesian islands are intracoupling. A province- or watershed-level study would classify some of those movements differently."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Plantations → mills → refineries → domestic consumers, biofuel facilities, and Indonesian export terminals.",
        "description": "Fresh fruit bunches, crude palm oil, kernel products, and processed products. GAPKI reports domestic consumption of 24.772 million tonnes across its covered products in 2025; this should not be treated as a crude-palm-oil-only figure. [T1:W2]"
      },
      {
        "category": "matter",
        "direction": "Plantations and mills → soils, treatment facilities, and waterways.",
        "description": "Fertilizers, nutrient losses, sediment, and palm oil mill effluent. Their destinations and impacts depend on land management and waste treatment. [T1:W10] [T1:W11]"
      },
      {
        "category": "capital",
        "direction": "Indonesian buyers, processors, employers, and public funds → growers, workers, and domestic investment.",
        "description": "Produce payments, wages, reinvestment of domestic and export earnings, and replanting support. These pathways should be traced rather than assuming that export earnings reach all producers equally. Replanting support exists, but financing and eligibility barriers remain. [T1:W18]"
      },
      {
        "category": "energy",
        "direction": "Biodiesel and biogas facilities → domestic energy users.",
        "description": "Energy supplied through domestic biodiesel use and mill-effluent-based biogas/electricity. One Bangka case study estimated approximately 696,000 kWh of electricity generation monthly; this is a site-specific estimate, not a national average. [T1:W2] [T1:W11]"
      },
      {
        "category": "information",
        "direction": "Regulators, buyers, certification bodies, and researchers ↔ mills and producers.",
        "description": "Production guidance, certification requirements, traceability information, and environmental monitoring. Information transmission is incomplete: a Sumatra study found weak awareness, training, traceability, and price differentiation associated with corporate zero-deforestation commitments. [T1:W17]"
      },
      {
        "category": "people",
        "direction": "Residential areas and domestic labour pools → plantations and mills.",
        "description": "Work-related movement within Indonesia. The supplied material establishes the sector’s employment importance, but does not provide a national origin–destination labour dataset. [T1:W15]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders**",
        "description": "Choose crops, cultivation practices, land expansion, replanting, and livelihood diversification."
      },
      {
        "level": "individuals / households",
        "name": "**Workers, local residents, and Indigenous communities**",
        "description": "Supply labour, use forest and water resources, and negotiate or contest plantation development."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, mills, refiners, and biodiesel producers**",
        "description": "Organize production, processing, procurement, investment, and waste management."
      },
      {
        "level": "governments / policymakers",
        "name": "**National and subnational authorities**",
        "description": "Determine permits, land-use rules, biodiesel policies, certification requirements, and labour enforcement."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Producer organizations, certification bodies, NGOs, and universities**",
        "description": "Provide representation, assessment, training, research, and scrutiny of environmental and social conditions."
      },
      {
        "level": "non-human agents",
        "name": "**Pollinating animals**",
        "description": "Actively mediate plantation pollination; pollination was among the ecological functions assessed in the Sumatra restoration experiment. [T1:W9]"
      }
    ],
    "causes": {
      "economic": [
        "Expected income, commodity prices, domestic food demand, and biofuel demand encourage cultivation and investment. Historical evidence shows positive associations between palm oil prices, industrial planting, and forest loss, but correlation alone does not establish causality. [T1:W4]",
        "Domestic demand must be analyzed alongside exports, rather than treated as a residual market. [T1:W1]"
      ],
      "political / institutional": [
        "Biodiesel mandates influence domestic demand; GAPKI links increased biodiesel use in 2025 to the move from B35 to B40. [T1:W2]",
        "Land allocation, permit governance, and sustainability certification shape production incentives and constraints. Presidential Regulation 16/2025 extends the ISPO framework across plantations, downstream industries, and bioenergy businesses. [T1:W20]"
      ],
      "technological / infrastructural": [
        "Mill and refining capacity enable production and downstream processing. The retrieved literature documents substantial historical growth in Indonesian processing capacity. [T1:2]",
        "Drainage infrastructure enables plantation use of peat landscapes but also generates persistent environmental consequences. [T1:W6]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia—participating smallholder households:** A Jambi panel study estimated a 13% average increase in consumption-based living standards among oil palm adopters. This is not a national welfare estimate. [T1:W12]",
        "**Indonesia—processing businesses:** Environmental improvements need not be privately profitable under existing conditions. The Bangka biogas assessment found environmental benefits but a negative net present value. [T1:W11]"
      ],
      "political / institutional": [
        "**Indonesia—regulated businesses and authorities:** The 2025 ISPO reform broadens formal sustainability obligations. Its legal requirements should not be mistaken for demonstrated compliance or environmental improvement. [T1:W20]"
      ],
      "ecological / biological": [
        "**Indonesia—forest and plantation landscapes:** Of old-growth forest loss during 2001–2019, approximately 3.09 million hectares eventually became oil palm plantations. This does not mean all Indonesian forest loss was caused by oil palm. [T1:W4]",
        "**Indonesia—existing plantations:** A five-year Sumatra experiment found that tree islands improved biodiversity and ecosystem functioning without reducing overall landscape-scale palm yield. Plantation restoration nevertheless does not replace protection of remaining natural forest. [T1:W9]"
      ],
      "cultural / social / demographic": [
        "**Indonesia—different community groups:** Welfare outcomes are uneven. A Kalimantan assessment found more favourable socioeconomic outcomes in already market-oriented villages than in remote, forest-dependent villages. [T1:W13]",
        "**Indonesia—affected Indigenous communities and workers:** Two investigated plantation cases documented land-rights and livelihood harms; the labour-inspection guide identifies enforcement challenges and workplace risks. Neither source establishes national violation rates. [T1:W14] [T1:W15]"
      ],
      "hydrological": [
        "**Indonesia—Kais River watershed:** Modeling estimated increased runoff and nutrient loading after plantation establishment, including 21% higher surface runoff. These are modeled changes in one watershed, not nationwide measurements. [T1:W10]"
      ],
      "climatic / atmospheric": [
        "**Indonesia—peat and processing landscapes:** Drained peat produces continuing emissions beyond initial clearance. Mill-effluent methane capture offers a separate emissions-reduction opportunity, although performance and profitability vary. [T1:W6] [T1:W11]"
      ],
      "geological / geomorphological": [
        "**Indonesia—Kais River watershed:** Modeled sediment yield increased by 16.9%, indicating a potential erosion and sedimentation burden associated with the studied land-cover change. [T1:W10]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia — palm products and smoke",
        "human_subsystem": "Producers, mills, exporters, land managers, and regulators.",
        "natural_subsystem": "Plantations, forests, peatlands, and fire-affected airsheds.",
        "geographic_scope": "Indonesia; relevant source areas require shipment and atmospheric tracing."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia — payments",
        "human_subsystem": "Exporters, processors, and upstream suppliers receiving commercial revenue.",
        "natural_subsystem": "Plantation–forest–peatland landscapes potentially affected by subsequent investment.",
        "geographic_scope": "Indonesia nationally."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm products",
        "human_subsystem": "Palm-product importers, processors, distributors, and consumers.",
        "natural_subsystem": "Domestic agroecosystems and water resources potentially affected by vegetable-oil sourcing and substitution; effects are unquantified.",
        "geographic_scope": "India’s national market."
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — payments",
        "human_subsystem": "Firms purchasing Indonesian palm products.",
        "natural_subsystem": "Agricultural land and water resources connected to domestic vegetable-oil supply.",
        "geographic_scope": "India; bilateral financial pathways are unresolved."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Malaysia — palm products and smoke",
        "human_subsystem": "Importing firms, downstream industries, smoke-exposed residents, and health services.",
        "natural_subsystem": "Plantation and forest landscapes and haze-exposed airsheds.",
        "geographic_scope": "Malaysia; trade and smoke-receptor locations require finer resolution."
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Malaysia — payments",
        "human_subsystem": "Firms purchasing Indonesian palm products.",
        "natural_subsystem": "Malaysian plantation and associated land–water systems; payment-related ecological effects are unmeasured.",
        "geographic_scope": "Malaysia nationally."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Singapore — smoke",
        "human_subsystem": "Exposed residents, workplaces, health services, and environmental authorities.",
        "natural_subsystem": "The urban airshed and exposed vegetation.",
        "geographic_scope": "Singapore."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India and Malaysia.",
        "description": "Palm-product exports. GAPKI reports exports to both markets in 2025, although the supplied summary does not provide bilateral tonnages. [T1:W2]"
      },
      {
        "category": "capital",
        "direction": "Indian and Malaysian buyers → Indonesian sellers.",
        "description": "Purchase payments associated with trade. National export receipts are reported, but these bilateral financial flows are not separately quantified. [T1:W2]"
      },
      {
        "category": "matter",
        "direction": "Indonesian fire-affected landscapes → Malaysia and Singapore.",
        "description": "Smoke and particulate pollution transported through the atmosphere. The regional pathway is supported, but the oil-palm-attributable and export-attributable fractions remain unresolved. [T1:W7] No cross-border river pollution or investment flow should be assumed merely because countries are adjacent."
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian producers and neighbouring-country consumers**",
        "description": "Make production and purchasing decisions."
      },
      {
        "level": "individuals / households",
        "name": "**Smoke-exposed residents**",
        "description": "Experience health and livelihood consequences."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian exporters and Indian/Malaysian importers**",
        "description": "Organize documented commodity exchange."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian and neighbouring-country authorities**",
        "description": "Influence trade conditions, fire prevention, environmental management, and exposure responses."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Research and civil-society organizations**",
        "description": "Assess regional impacts and inform management; specific operational cross-border partnerships require further documentation."
      }
    ],
    "causes": {
      "economic": [
        "Neighbouring-market demand and Indonesian sales opportunities sustain trade with India and Malaysia. [T1:W2]"
      ],
      "political / institutional": [
        "Indonesian export restrictions can alter supplies available to adjacent buyers. The April–May 2022 restrictions provide a documented policy episode, although their bilateral effects require separate estimation. [T1:W3]"
      ],
      "climatic / atmospheric": [
        "Dry-season fires and atmospheric transport connect Indonesian source landscapes with neighbouring populations. Plantation-related contributions must be separated from other land uses. [T1:W7]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Trade generates revenue opportunities for exporters and upstream producers.",
        "**India and Malaysia:** Imports contribute to palm-product supply. Export restrictions can increase importer costs and uncertainty, but the supplied evidence does not quantify these effects separately for either country. [T1:W2] [T1:W3]"
      ],
      "climatic / atmospheric": [
        "**Indonesia, Malaysia, and Singapore:** Regional fire events degrade air quality. The available evidence does not justify assigning all haze to oil palm. [T1:W7]"
      ],
      "cultural / social / demographic": [
        "**Malaysia and Singapore:** The restoration study identifies potential health benefits from reducing Indonesian peat fires. These are modeled benefits under a restoration counterfactual, not observed outcomes of an implemented programme or palm-oil-only estimates. [T1:W7]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — palm products",
        "human_subsystem": "Producers, processors, exporters, and trade authorities.",
        "natural_subsystem": "Plantations, forests, peatlands, soils, and watersheds.",
        "geographic_scope": "Indonesia, with shipment origins requiring plantation-to-market tracing."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and information",
        "human_subsystem": "Exporters, producers, regulators, and certification participants.",
        "natural_subsystem": "Production landscapes potentially affected by revenues and management requirements.",
        "geographic_scope": "Indonesia nationally."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm products",
        "human_subsystem": "Importers, processors, downstream users, and consumers.",
        "natural_subsystem": "Domestic agroecosystems and water resources; substitution effects are unmeasured.",
        "geographic_scope": "China’s national market."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — payments",
        "human_subsystem": "Firms purchasing Indonesian palm products.",
        "natural_subsystem": "Agricultural land and water resources linked to vegetable-oil supply.",
        "geographic_scope": "China; bilateral payment pathways are unquantified."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm products",
        "human_subsystem": "Importers, processors, distributors, and consumers.",
        "natural_subsystem": "Domestic agricultural ecosystems and water resources; sourcing effects are unmeasured.",
        "geographic_scope": "Pakistan’s national market."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — payments",
        "human_subsystem": "Importing firms purchasing Indonesian products.",
        "natural_subsystem": "Agricultural land and water systems linked to domestic consumption.",
        "geographic_scope": "Pakistan."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Bangladesh — palm products",
        "human_subsystem": "Importers and downstream users.",
        "natural_subsystem": "Domestic agroecosystems and water resources; environmental consequences are unassessed.",
        "geographic_scope": "Bangladesh’s national market."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Bangladesh — payments",
        "human_subsystem": "Firms purchasing Indonesian palm products.",
        "natural_subsystem": "Agricultural land and water resources associated with domestic supply choices.",
        "geographic_scope": "Bangladesh."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — palm products",
        "human_subsystem": "Importers, manufacturers, consumers, and relevant biofuel businesses.",
        "natural_subsystem": "Agricultural ecosystems, forests, water resources, and atmospheric conditions implicated in sustainability objectives.",
        "geographic_scope": "EU market; member-state destinations are not disaggregated here."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments and requirements",
        "human_subsystem": "Purchasing firms, EU institutions, and market regulators.",
        "natural_subsystem": "Agricultural, forest, and climate systems that environmental policies seek to protect.",
        "geographic_scope": "EU market and regulatory jurisdiction."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States — palm products",
        "human_subsystem": "Importers and downstream users; product end uses require disaggregation.",
        "natural_subsystem": "Agricultural ecosystems, water resources, and airsheds; importer-side effects are unmeasured.",
        "geographic_scope": "United States market."
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States — payments and policy signals",
        "human_subsystem": "Purchasing firms and relevant market/energy regulators.",
        "natural_subsystem": "Agricultural and atmospheric systems relevant to energy and environmental policy.",
        "geographic_scope": "United States.",
        "description": "#### Candidate spillover systems Malaysia and Singapore can be **third parties to Indonesia–distant-buyer trade**, even though they are geographically adjacent to Indonesia. Their exposure to Indonesian smoke is supported; the additional causal link from distant palm-oil demand to particular fires is not established."
      },
      {
        "role": "spillover",
        "name": "Malaysia — candidate for export-linked effects",
        "human_subsystem": "Smoke-exposed communities, workers, and health services.",
        "natural_subsystem": "Malaysian airsheds and exposed vegetation; ecological injury is not quantified.",
        "geographic_scope": "Malaysian smoke-receptor areas, requiring source–receptor mapping."
      },
      {
        "role": "spillover",
        "name": "Singapore — candidate for export-linked effects",
        "human_subsystem": "Residents, workplaces, and healthcare services affected by smoke exposure.",
        "natural_subsystem": "The urban airshed and exposed vegetation.",
        "geographic_scope": "Singapore."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, Bangladesh, EU, and United States.",
        "description": "Crude and processed palm products. GAPKI reports 32.343 million tonnes of covered exports in 2025, but this national total also includes adjacent destinations; it is not a telecoupling-only total. [T1:W2]"
      },
      {
        "category": "capital",
        "direction": "Distant importing firms → Indonesian sellers.",
        "description": "Commercial payments. National receipts reached US$35.87 billion in 2025 across all destinations; bilateral payments and their distribution within Indonesia remain untraced. [T1:W2]"
      },
      {
        "category": "information",
        "direction": "Foreign regulators, buyers, and certification bodies → Indonesian authorities, exporters, mills, and growers.",
        "description": "Demand signals, sustainability standards, bioenergy rules, and due-diligence requirements. Historical biofuel-policy drivers should be distinguished from later market-access conditions. [T1:4] [T1:W21]"
      },
      {
        "category": "information",
        "direction": "Indonesian producers and intermediaries → importing firms and regulators.",
        "description": "Traceability, plot-location, legality, and production information required for due diligence. A regulatory requirement is not proof that this information already flows comprehensively or accurately. [T1:W21] [T1:W17] **Embodied-flow accounting:** Exported products can be associated with production water use, energy use, emissions, and pollution burdens. These are not additional physical shipments of polluted water or carbon emissions. In particular, **grey water footprint is a hypothetical dilution volume**, not water physically exported in palm oil. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and workers, and distant consumers**",
        "description": "Participate in production and consumption decisions."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation groups, processors, traders, importers, and manufacturers**",
        "description": "Connect production with distant markets and determine sourcing conditions."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian authorities and importing-market regulators**",
        "description": "Establish export conditions, bioenergy rules, and environmental requirements."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, certification bodies, producer organizations, NGOs, and research institutions**",
        "description": "Develop standards, assess compliance, communicate impacts, and represent affected groups."
      }
    ],
    "causes": {
      "economic": [
        "Food, industrial, and energy demand connects foreign consumption with Indonesian production and investment incentives. [T1:4]"
      ],
      "political / institutional": [
        "Foreign renewable-energy policies are identified as historical demand drivers in the retrieved literature. [T1:4]",
        "Environmental requirements can also constrain or reshape market access. The EU deforestation-free framework requires due diligence and plot-level traceability. [T1:W21]",
        "Historical U.S. bioenergy-policy effects should not be interpreted as automatic eligibility: the supplied 2026 USDA report states that Indonesian palm biodiesel does not meet the U.S. Renewable Fuel Standard’s minimum greenhouse-gas savings threshold. [T1:W23]"
      ],
      "technological / infrastructural": [
        "Indonesian processing capacity and international commodity logistics enable trade in differentiated products rather than crude oil alone. [T1:2] [T1:W2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia—commodity sender/payment receiver:** Exports generate substantial commercial earnings, but aggregate receipts do not establish how benefits are distributed among firms, workers, and smallholders. [T1:W2]",
        "**Distant receiving markets:** Imports provide palm products, while Indonesian restrictions can transmit uncertainty and higher costs internationally. Country-specific welfare effects are not quantified here. [T1:W3]"
      ],
      "ecological / biological": [
        "**Indonesia—sending system:** Export-linked production can contribute to forest conversion and fragmentation. The retrieved work explicitly connects distant demand with Indonesian environmental burdens, but does not justify assigning all plantation expansion or forest loss to exports. [T1:1] [T1:4]"
      ],
      "hydrological": [
        "**Indonesia—sending system:** Fertilizer-related pollution and production water requirements can be attributed to exported products through footprint accounting. The actual water-quality impacts remain in producing watersheds; they are not physically transported to consumers. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia—production emissions; receiving markets—consumption attribution:** Forest and peat conversion can undermine intended climate benefits of palm-based biofuels. Persistent peat emissions make a clearance-only carbon account incomplete. [T1:4] [T1:W6]"
      ],
      "cultural / social / demographic": [
        "**Indonesia—production communities:** Trade-linked livelihoods can coexist with unequal access to benefits and documented land-rights harms. The export-attributable share of those outcomes remains uncertain. [T1:W12] [T1:W13] [T1:W14]",
        "**Malaysia and Singapore—candidate spillover systems:** Health effects are plausible where export-linked production contributes to fires, but the available study establishes broader Indonesian fire impacts rather than this complete causal chain. [T1:W7]"
      ],
      "political / institutional": [
        "**Indonesia and EU:** Sustainability-related market rules have produced documented trade disputes. The WTO panel recognized legitimate environmental objectives while finding discriminatory features in particular measures’ design or implementation; this is neither a finding that all environmental restrictions are unlawful nor an environmental impact assessment. [T1:W22]",
        "**Indonesia—producers supplying committed buyers:** Corporate commitments do not necessarily translate into strong producer awareness, training, traceability, or differentiated prices. [T1:W17]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Demand from adjacent and distant buyers can strengthen incentives for production and investment within Indonesia. However, domestic consumption—especially biofuel use—also generates substantial demand. The evidence therefore supports analyzing intracoupling, pericoupling, and telecoupling together, rather than assuming exports are the dominant cause of every environmental pressure. Price–planting relationships support a mechanism but do not by themselves identify causation. [T1:W1] [T1:W2] [T1:W4]",
    "**Spatial tradeoffs:** Importing systems obtain commodities while Indonesian production landscapes bear much of the associated forest, peat, and water burden. Embodied-footprint accounting makes this distribution visible, but it should not imply that all benefits occur abroad or all costs occur in Indonesia: domestic consumers and producers also benefit, and regional smoke can affect neighbouring countries. [T1:1] [T1:4] [T1:W7]",
    "**Offset:** International sustainability standards can change management within Indonesia, yet improvements inside certified supply bases need not translate into equivalent overall reductions. A reviewed Kalimantan analysis found heterogeneous positive and negative effects outside certified areas and a statistically insignificant combined impact in that particular assessment. These nearby-estate effects are within intracoupling at the chosen national boundary, not automatically pericoupling. [T1:5]",
    "**Coupling transformations:** Indonesia’s April 28–May 23, 2022 export restrictions temporarily weakened international commodity exchange, illustrating decoupling affecting both adjacent and distant relationships. Lifting the restrictions enabled recoupling, but monthly bilateral data would be needed to determine its timing and completeness. [T1:W3]"
  ],
  "research_gaps": [
    "**Confirm the analytical scope.** Which years, products—crude oil, refined products, kernel oil, biodiesel—and sustainability outcomes should the study cover? Is Indonesia the final system boundary, or should provinces, watersheds, or plantation landscapes be separate systems?",
    "**Connect domestic and foreign demand to specific production origins.** Link plantations → mills → refineries → domestic buyers/export destinations. Harmonize product definitions and avoid double counting intermediate and processed products. Distinguish annual clearing from historical deforestation exposure and delayed planting on cleared land. [T1:W1] [T1:W5]",
    "**Estimate causal contributions rather than correlations alone.** Use plantation/mill panels and carefully designed comparisons around policy changes, such as the 2022 restrictions or biodiesel changes, while accounting for prices, weather, enforcement, and concurrent policies. [T1:W3]",
    "**Quantify spillover pathways and attribution.** Combine concession and land-cover data with fire inventories and atmospheric source–receptor modeling to estimate oil-palm-related smoke exposure. Also examine effects beyond certified supply bases rather than measuring certified properties alone. [T1:W7] [T1:5]",
    "**Measure distributional outcomes consistently.** Compare independent and tied smallholders, workers, landless households, Indigenous communities, and women. Reconcile differing labour-intensity claims in the supplied sources rather than applying a single national coefficient. [T1:2] [T1:W12] [T1:W14]",
    "**Evaluate flow-based governance.** Trace who supplies information, finance, technical assistance, and compliance payments—and who bears costs. Assess ISPO, corporate commitments, and importing-country requirements separately, including whether independent smallholders receive workable support and whether measurable environmental and social outcomes improve. [T1:W17] [T1:W20] [T1:W21]"
  ],
  "evidence_coverage_note": "**Strongest support:** Documented export destinations and commercial totals come from GAPKI, with Trase corroborating several major markets; the exact 2025 figures nevertheless rest on an industry release. Multiple studies support concerns about forest conversion, delayed conversion, and persistent peat emissions, although their periods and accounting boundaries differ. [T1:W1] [T1:W2] [T1:W4] [T1:W5] [T1:W6] The two Rulli extracts are from the same paper, not independent corroboration. [T1:1] [T1:4]\n\n**Limited geographic or causal coverage:** The watershed, restoration, and biogas results concern particular sites and cannot be scaled nationally without additional evidence. Regional haze evidence covers multiple land uses and does not establish export-induced palm-oil impacts. The broad regional outline does not independently establish specific bilateral investment or transboundary water-pollution flows. [T1:W9] [T1:W10] [T1:W11] [T1:W7] [T1:7]\n\n**Policy evidence versus outcomes:** ISPO and EU sources establish legal requirements, not achieved conservation or equitable compliance. Historical RSPO findings cannot be treated as evaluations of the 2025 ISPO reform or later importing-country rules. Trase’s historical exposure indicator must also remain distinct from annual new deforestation. [T1:W20] [T1:W21] [T1:W16] [T1:W1]\n\n**Inferred without direct measurement:** Bilateral payment pathways, importer-side ecological effects, and export-attributable fractions of local damage remain analytical mechanisms or hypotheses—not quantified findings. Malaysia and Singapore are therefore candidate spillover systems for distant palm-oil trade, while their broader smoke exposure is supported. This assessment relies on the supplied excerpts and source summaries, not independently re-examined full papers or primary datasets.",
  "raw_text": "## 1. Coupling Classification\n\nFollowing Liu et al. (2013) and Liu (2017), the key question is **how demand, production, and governance connect places—and where the resulting sustainability benefits and costs occur**.\n\n**Working boundary:** Indonesia is the focal national coupled human and natural system (CHANS). This is a preliminary assessment: the supplied evidence covers different periods, products, and locations, rather than one consistent national accounting year.\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, employment, environmental change, and domestic reinvestment occur within Indonesia. Domestic demand is important: Trase estimates that it accounted for 53% of 2024 production and 67% of assessed historical deforestation exposure—not 67% of that year’s new clearing. [T1:W1]\n- **Pericoupling:** Indonesia exports palm products to adjacent India and Malaysia. Indonesian fire emissions also reach Malaysia and Singapore, although the available regional fire study does not isolate the share attributable to oil palm, much less exports. [T1:W2] [T1:W7]\n- **Telecoupling:** Exports connect Indonesia with distant markets including China, Pakistan, Bangladesh, the European Union, and the United States. Payments, market signals, and sustainability requirements connect these markets back to Indonesian producers. [T1:W2] [T1:4]\n\n**Boundary clarification:** Under the supplied maritime-adjacency definition, **Indonesia–India trade is pericoupling**, even though the retrieved telecoupling summary groups India with distant importers. Classification must follow the study’s explicit spatial boundaries, not simply whether trade is international. [T1:4]\n\n**Relevant telecoupling category:** Primarily **trade**. Embodied pollution is an attribute of commodity production and consumption accounting; it is not, by itself, evidence of physical **waste transfer**.\n\n---\n\n## 2. Intracoupling Analysis — Within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia**\n- **Human subsystem:** Independent and tied smallholders, plantation companies, state-owned estates, workers, Indigenous and other local communities, mills, refiners, domestic consumers, biofuel producers, and national/subnational governments.\n- **Natural subsystem:** Oil palm plantations, remaining tropical forests, peatlands, biodiversity, soils, rivers, groundwater, and airsheds.\n- **Geographic scope:** Indonesia nationally, with major production landscapes in Sumatra and Kalimantan and expanding production frontiers in the Papua region. [T1:2] [T1:W19]\n\nAt this boundary, even long-distance movements between Indonesian islands are intracoupling. A province- or watershed-level study would classify some of those movements differently.\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Plantations → mills → refineries → domestic consumers, biofuel facilities, and Indonesian export terminals.\n- **Description:** Fresh fruit bunches, crude palm oil, kernel products, and processed products. GAPKI reports domestic consumption of 24.772 million tonnes across its covered products in 2025; this should not be treated as a crude-palm-oil-only figure. [T1:W2]\n\n**Matter Flow**\n- **Direction:** Plantations and mills → soils, treatment facilities, and waterways.\n- **Description:** Fertilizers, nutrient losses, sediment, and palm oil mill effluent. Their destinations and impacts depend on land management and waste treatment. [T1:W10] [T1:W11]\n\n**Capital Flow**\n- **Direction:** Indonesian buyers, processors, employers, and public funds → growers, workers, and domestic investment.\n- **Description:** Produce payments, wages, reinvestment of domestic and export earnings, and replanting support. These pathways should be traced rather than assuming that export earnings reach all producers equally. Replanting support exists, but financing and eligibility barriers remain. [T1:W18]\n\n**Energy Flow**\n- **Direction:** Biodiesel and biogas facilities → domestic energy users.\n- **Description:** Energy supplied through domestic biodiesel use and mill-effluent-based biogas/electricity. One Bangka case study estimated approximately 696,000 kWh of electricity generation monthly; this is a site-specific estimate, not a national average. [T1:W2] [T1:W11]\n\n**Information Flow**\n- **Direction:** Regulators, buyers, certification bodies, and researchers ↔ mills and producers.\n- **Description:** Production guidance, certification requirements, traceability information, and environmental monitoring. Information transmission is incomplete: a Sumatra study found weak awareness, training, traceability, and price differentiation associated with corporate zero-deforestation commitments. [T1:W17]\n\n**People Flow**\n- **Direction:** Residential areas and domestic labour pools → plantations and mills.\n- **Description:** Work-related movement within Indonesia. The supplied material establishes the sector’s employment importance, but does not provide a national origin–destination labour dataset. [T1:W15]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders:** Choose crops, cultivation practices, land expansion, replanting, and livelihood diversification.\n- [Individuals / households] **Workers, local residents, and Indigenous communities:** Supply labour, use forest and water resources, and negotiate or contest plantation development.\n- [Firms / traders / corporations] **Plantation companies, mills, refiners, and biodiesel producers:** Organize production, processing, procurement, investment, and waste management.\n- [Governments / policymakers] **National and subnational authorities:** Determine permits, land-use rules, biodiesel policies, certification requirements, and labour enforcement.\n- [Organizations / NGOs] **Producer organizations, certification bodies, NGOs, and universities:** Provide representation, assessment, training, research, and scrutiny of environmental and social conditions.\n- [Non-human agents] **Pollinating animals:** Actively mediate plantation pollination; pollination was among the ecological functions assessed in the Sumatra restoration experiment. [T1:W9]\n\n### 2.4 Causes\n\n**Economic**\n- Expected income, commodity prices, domestic food demand, and biofuel demand encourage cultivation and investment. Historical evidence shows positive associations between palm oil prices, industrial planting, and forest loss, but correlation alone does not establish causality. [T1:W4]\n- Domestic demand must be analyzed alongside exports, rather than treated as a residual market. [T1:W1]\n\n**Political / Institutional**\n- Biodiesel mandates influence domestic demand; GAPKI links increased biodiesel use in 2025 to the move from B35 to B40. [T1:W2]\n- Land allocation, permit governance, and sustainability certification shape production incentives and constraints. Presidential Regulation 16/2025 extends the ISPO framework across plantations, downstream industries, and bioenergy businesses. [T1:W20]\n\n**Technological / Infrastructural**\n- Mill and refining capacity enable production and downstream processing. The retrieved literature documents substantial historical growth in Indonesian processing capacity. [T1:2]\n- Drainage infrastructure enables plantation use of peat landscapes but also generates persistent environmental consequences. [T1:W6]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia—participating smallholder households:** A Jambi panel study estimated a 13% average increase in consumption-based living standards among oil palm adopters. This is not a national welfare estimate. [T1:W12]\n- **Indonesia—processing businesses:** Environmental improvements need not be privately profitable under existing conditions. The Bangka biogas assessment found environmental benefits but a negative net present value. [T1:W11]\n\n**Political / Institutional**\n- **Indonesia—regulated businesses and authorities:** The 2025 ISPO reform broadens formal sustainability obligations. Its legal requirements should not be mistaken for demonstrated compliance or environmental improvement. [T1:W20]\n\n**Ecological / Biological**\n- **Indonesia—forest and plantation landscapes:** Of old-growth forest loss during 2001–2019, approximately 3.09 million hectares eventually became oil palm plantations. This does not mean all Indonesian forest loss was caused by oil palm. [T1:W4]\n- **Indonesia—existing plantations:** A five-year Sumatra experiment found that tree islands improved biodiversity and ecosystem functioning without reducing overall landscape-scale palm yield. Plantation restoration nevertheless does not replace protection of remaining natural forest. [T1:W9]\n\n**Cultural / Social / Demographic**\n- **Indonesia—different community groups:** Welfare outcomes are uneven. A Kalimantan assessment found more favourable socioeconomic outcomes in already market-oriented villages than in remote, forest-dependent villages. [T1:W13]\n- **Indonesia—affected Indigenous communities and workers:** Two investigated plantation cases documented land-rights and livelihood harms; the labour-inspection guide identifies enforcement challenges and workplace risks. Neither source establishes national violation rates. [T1:W14] [T1:W15]\n\n**Hydrological**\n- **Indonesia—Kais River watershed:** Modeling estimated increased runoff and nutrient loading after plantation establishment, including 21% higher surface runoff. These are modeled changes in one watershed, not nationwide measurements. [T1:W10]\n\n**Climatic / Atmospheric**\n- **Indonesia—peat and processing landscapes:** Drained peat produces continuing emissions beyond initial clearance. Mill-effluent methane capture offers a separate emissions-reduction opportunity, although performance and profitability vary. [T1:W6] [T1:W11]\n\n**Geological / Geomorphological**\n- **Indonesia—Kais River watershed:** Modeled sediment yield increased by 16.9%, indicating a potential erosion and sedimentation burden associated with the studied land-cover change. [T1:W10]\n\n---\n\n## 3. Pericoupling Analysis — Adjacent Systems\n\n### 3.1 Systems Identification\n\nPayments below are the transaction counterparts of documented trade. Their bilateral amounts and final beneficiaries have not been independently traced in the supplied evidence.\n\n**Sending System (adjacent): Indonesia — palm products and smoke**\n- **Human subsystem:** Producers, mills, exporters, land managers, and regulators.\n- **Natural subsystem:** Plantations, forests, peatlands, and fire-affected airsheds.\n- **Geographic scope:** Indonesia; relevant source areas require shipment and atmospheric tracing.\n\n**Receiving System (adjacent): Indonesia — payments**\n- **Human subsystem:** Exporters, processors, and upstream suppliers receiving commercial revenue.\n- **Natural subsystem:** Plantation–forest–peatland landscapes potentially affected by subsequent investment.\n- **Geographic scope:** Indonesia nationally.\n\n**Receiving System (adjacent): India — palm products**\n- **Human subsystem:** Palm-product importers, processors, distributors, and consumers.\n- **Natural subsystem:** Domestic agroecosystems and water resources potentially affected by vegetable-oil sourcing and substitution; effects are unquantified.\n- **Geographic scope:** India’s national market.\n\n**Sending System (adjacent): India — payments**\n- **Human subsystem:** Firms purchasing Indonesian palm products.\n- **Natural subsystem:** Agricultural land and water resources connected to domestic vegetable-oil supply.\n- **Geographic scope:** India; bilateral financial pathways are unresolved.\n\n**Receiving System (adjacent): Malaysia — palm products and smoke**\n- **Human subsystem:** Importing firms, downstream industries, smoke-exposed residents, and health services.\n- **Natural subsystem:** Plantation and forest landscapes and haze-exposed airsheds.\n- **Geographic scope:** Malaysia; trade and smoke-receptor locations require finer resolution.\n\n**Sending System (adjacent): Malaysia — payments**\n- **Human subsystem:** Firms purchasing Indonesian palm products.\n- **Natural subsystem:** Malaysian plantation and associated land–water systems; payment-related ecological effects are unmeasured.\n- **Geographic scope:** Malaysia nationally.\n\n**Receiving System (adjacent): Singapore — smoke**\n- **Human subsystem:** Exposed residents, workplaces, health services, and environmental authorities.\n- **Natural subsystem:** The urban airshed and exposed vegetation.\n- **Geographic scope:** Singapore.\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India and Malaysia.\n- **Description:** Palm-product exports. GAPKI reports exports to both markets in 2025, although the supplied summary does not provide bilateral tonnages. [T1:W2]\n\n**Capital Flow**\n- **Direction:** Indian and Malaysian buyers → Indonesian sellers.\n- **Description:** Purchase payments associated with trade. National export receipts are reported, but these bilateral financial flows are not separately quantified. [T1:W2]\n\n**Matter Flow**\n- **Direction:** Indonesian fire-affected landscapes → Malaysia and Singapore.\n- **Description:** Smoke and particulate pollution transported through the atmosphere. The regional pathway is supported, but the oil-palm-attributable and export-attributable fractions remain unresolved. [T1:W7]\n\nNo cross-border river pollution or investment flow should be assumed merely because countries are adjacent.\n\n### 3.3 Agents\n\n- [Individuals / households] **Indonesian producers and neighbouring-country consumers:** Make production and purchasing decisions.\n- [Individuals / households] **Smoke-exposed residents:** Experience health and livelihood consequences.\n- [Firms / traders / corporations] **Indonesian exporters and Indian/Malaysian importers:** Organize documented commodity exchange.\n- [Governments / policymakers] **Indonesian and neighbouring-country authorities:** Influence trade conditions, fire prevention, environmental management, and exposure responses.\n- [Organizations / NGOs] **Research and civil-society organizations:** Assess regional impacts and inform management; specific operational cross-border partnerships require further documentation.\n\n### 3.4 Causes\n\n**Economic**\n- Neighbouring-market demand and Indonesian sales opportunities sustain trade with India and Malaysia. [T1:W2]\n\n**Political / Institutional**\n- Indonesian export restrictions can alter supplies available to adjacent buyers. The April–May 2022 restrictions provide a documented policy episode, although their bilateral effects require separate estimation. [T1:W3]\n\n**Climatic / Atmospheric**\n- Dry-season fires and atmospheric transport connect Indonesian source landscapes with neighbouring populations. Plantation-related contributions must be separated from other land uses. [T1:W7]\n\n### 3.5 Effects\n\n**Economic**\n- **Indonesia:** Trade generates revenue opportunities for exporters and upstream producers.\n- **India and Malaysia:** Imports contribute to palm-product supply. Export restrictions can increase importer costs and uncertainty, but the supplied evidence does not quantify these effects separately for either country. [T1:W2] [T1:W3]\n\n**Climatic / Atmospheric**\n- **Indonesia, Malaysia, and Singapore:** Regional fire events degrade air quality. The available evidence does not justify assigning all haze to oil palm. [T1:W7]\n\n**Cultural / Social / Demographic**\n- **Malaysia and Singapore:** The restoration study identifies potential health benefits from reducing Indonesian peat fires. These are modeled benefits under a restoration counterfactual, not observed outcomes of an implemented programme or palm-oil-only estimates. [T1:W7]\n\n---\n\n## 4. Telecoupling Analysis — Distant Systems\n\n### 4.1 Systems Identification\n\nImporter ecosystems are identified below to define complete CHANS, not to claim measured environmental effects. For most receiving countries, the supplied evidence establishes trade but does not assess domestic ecological consequences.\n\n**Sending System (distant): Indonesia — palm products**\n- **Human subsystem:** Producers, processors, exporters, and trade authorities.\n- **Natural subsystem:** Plantations, forests, peatlands, soils, and watersheds.\n- **Geographic scope:** Indonesia, with shipment origins requiring plantation-to-market tracing.\n\n**Receiving System (distant): Indonesia — payments and information**\n- **Human subsystem:** Exporters, producers, regulators, and certification participants.\n- **Natural subsystem:** Production landscapes potentially affected by revenues and management requirements.\n- **Geographic scope:** Indonesia nationally.\n\n**Receiving System (distant): China — palm products**\n- **Human subsystem:** Importers, processors, downstream users, and consumers.\n- **Natural subsystem:** Domestic agroecosystems and water resources; substitution effects are unmeasured.\n- **Geographic scope:** China’s national market.\n\n**Sending System (distant): China — payments**\n- **Human subsystem:** Firms purchasing Indonesian palm products.\n- **Natural subsystem:** Agricultural land and water resources linked to vegetable-oil supply.\n- **Geographic scope:** China; bilateral payment pathways are unquantified.\n\n**Receiving System (distant): Pakistan — palm products**\n- **Human subsystem:** Importers, processors, distributors, and consumers.\n- **Natural subsystem:** Domestic agricultural ecosystems and water resources; sourcing effects are unmeasured.\n- **Geographic scope:** Pakistan’s national market.\n\n**Sending System (distant): Pakistan — payments**\n- **Human subsystem:** Importing firms purchasing Indonesian products.\n- **Natural subsystem:** Agricultural land and water systems linked to domestic consumption.\n- **Geographic scope:** Pakistan.\n\n**Receiving System (distant): Bangladesh — palm products**\n- **Human subsystem:** Importers and downstream users.\n- **Natural subsystem:** Domestic agroecosystems and water resources; environmental consequences are unassessed.\n- **Geographic scope:** Bangladesh’s national market.\n\n**Sending System (distant): Bangladesh — payments**\n- **Human subsystem:** Firms purchasing Indonesian palm products.\n- **Natural subsystem:** Agricultural land and water resources associated with domestic supply choices.\n- **Geographic scope:** Bangladesh.\n\n**Receiving System (distant): European Union — palm products**\n- **Human subsystem:** Importers, manufacturers, consumers, and relevant biofuel businesses.\n- **Natural subsystem:** Agricultural ecosystems, forests, water resources, and atmospheric conditions implicated in sustainability objectives.\n- **Geographic scope:** EU market; member-state destinations are not disaggregated here.\n\n**Sending System (distant): European Union — payments and requirements**\n- **Human subsystem:** Purchasing firms, EU institutions, and market regulators.\n- **Natural subsystem:** Agricultural, forest, and climate systems that environmental policies seek to protect.\n- **Geographic scope:** EU market and regulatory jurisdiction.\n\n**Receiving System (distant): United States — palm products**\n- **Human subsystem:** Importers and downstream users; product end uses require disaggregation.\n- **Natural subsystem:** Agricultural ecosystems, water resources, and airsheds; importer-side effects are unmeasured.\n- **Geographic scope:** United States market.\n\n**Sending System (distant): United States — payments and policy signals**\n- **Human subsystem:** Purchasing firms and relevant market/energy regulators.\n- **Natural subsystem:** Agricultural and atmospheric systems relevant to energy and environmental policy.\n- **Geographic scope:** United States.\n\n#### Candidate spillover systems\n\nMalaysia and Singapore can be **third parties to Indonesia–distant-buyer trade**, even though they are geographically adjacent to Indonesia. Their exposure to Indonesian smoke is supported; the additional causal link from distant palm-oil demand to particular fires is not established.\n\n**Spillover System: Malaysia — candidate for export-linked effects**\n- **Human subsystem:** Smoke-exposed communities, workers, and health services.\n- **Natural subsystem:** Malaysian airsheds and exposed vegetation; ecological injury is not quantified.\n- **Geographic scope:** Malaysian smoke-receptor areas, requiring source–receptor mapping.\n\n**Spillover System: Singapore — candidate for export-linked effects**\n- **Human subsystem:** Residents, workplaces, and healthcare services affected by smoke exposure.\n- **Natural subsystem:** The urban airshed and exposed vegetation.\n- **Geographic scope:** Singapore.\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, Bangladesh, EU, and United States.\n- **Description:** Crude and processed palm products. GAPKI reports 32.343 million tonnes of covered exports in 2025, but this national total also includes adjacent destinations; it is not a telecoupling-only total. [T1:W2]\n\n**Capital Flow**\n- **Direction:** Distant importing firms → Indonesian sellers.\n- **Description:** Commercial payments. National receipts reached US$35.87 billion in 2025 across all destinations; bilateral payments and their distribution within Indonesia remain untraced. [T1:W2]\n\n**Information Flow**\n- **Direction:** Foreign regulators, buyers, and certification bodies → Indonesian authorities, exporters, mills, and growers.\n- **Description:** Demand signals, sustainability standards, bioenergy rules, and due-diligence requirements. Historical biofuel-policy drivers should be distinguished from later market-access conditions. [T1:4] [T1:W21]\n\n**Information Flow**\n- **Direction:** Indonesian producers and intermediaries → importing firms and regulators.\n- **Description:** Traceability, plot-location, legality, and production information required for due diligence. A regulatory requirement is not proof that this information already flows comprehensively or accurately. [T1:W21] [T1:W17]\n\n**Embodied-flow accounting:** Exported products can be associated with production water use, energy use, emissions, and pollution burdens. These are not additional physical shipments of polluted water or carbon emissions. In particular, **grey water footprint is a hypothetical dilution volume**, not water physically exported in palm oil. [T1:1] [T1:4]\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers, and distant consumers:** Participate in production and consumption decisions.\n- [Firms / traders / corporations] **Plantation groups, processors, traders, importers, and manufacturers:** Connect production with distant markets and determine sourcing conditions.\n- [Governments / policymakers] **Indonesian authorities and importing-market regulators:** Establish export conditions, bioenergy rules, and environmental requirements.\n- [Organizations / NGOs] **RSPO, certification bodies, producer organizations, NGOs, and research institutions:** Develop standards, assess compliance, communicate impacts, and represent affected groups.\n\n### 4.4 Causes\n\n**Economic**\n- Food, industrial, and energy demand connects foreign consumption with Indonesian production and investment incentives. [T1:4]\n\n**Political / Institutional**\n- Foreign renewable-energy policies are identified as historical demand drivers in the retrieved literature. [T1:4]\n- Environmental requirements can also constrain or reshape market access. The EU deforestation-free framework requires due diligence and plot-level traceability. [T1:W21]\n- Historical U.S. bioenergy-policy effects should not be interpreted as automatic eligibility: the supplied 2026 USDA report states that Indonesian palm biodiesel does not meet the U.S. Renewable Fuel Standard’s minimum greenhouse-gas savings threshold. [T1:W23]\n\n**Technological / Infrastructural**\n- Indonesian processing capacity and international commodity logistics enable trade in differentiated products rather than crude oil alone. [T1:2] [T1:W2]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia—commodity sender/payment receiver:** Exports generate substantial commercial earnings, but aggregate receipts do not establish how benefits are distributed among firms, workers, and smallholders. [T1:W2]\n- **Distant receiving markets:** Imports provide palm products, while Indonesian restrictions can transmit uncertainty and higher costs internationally. Country-specific welfare effects are not quantified here. [T1:W3]\n\n**Ecological / Biological**\n- **Indonesia—sending system:** Export-linked production can contribute to forest conversion and fragmentation. The retrieved work explicitly connects distant demand with Indonesian environmental burdens, but does not justify assigning all plantation expansion or forest loss to exports. [T1:1] [T1:4]\n\n**Hydrological**\n- **Indonesia—sending system:** Fertilizer-related pollution and production water requirements can be attributed to exported products through footprint accounting. The actual water-quality impacts remain in producing watersheds; they are not physically transported to consumers. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia—production emissions; receiving markets—consumption attribution:** Forest and peat conversion can undermine intended climate benefits of palm-based biofuels. Persistent peat emissions make a clearance-only carbon account incomplete. [T1:4] [T1:W6]\n\n**Cultural / Social / Demographic**\n- **Indonesia—production communities:** Trade-linked livelihoods can coexist with unequal access to benefits and documented land-rights harms. The export-attributable share of those outcomes remains uncertain. [T1:W12] [T1:W13] [T1:W14]\n- **Malaysia and Singapore—candidate spillover systems:** Health effects are plausible where export-linked production contributes to fires, but the available study establishes broader Indonesian fire impacts rather than this complete causal chain. [T1:W7]\n\n**Political / Institutional**\n- **Indonesia and EU:** Sustainability-related market rules have produced documented trade disputes. The WTO panel recognized legitimate environmental objectives while finding discriminatory features in particular measures’ design or implementation; this is neither a finding that all environmental restrictions are unlawful nor an environmental impact assessment. [T1:W22]\n- **Indonesia—producers supplying committed buyers:** Corporate commitments do not necessarily translate into strong producer awareness, training, traceability, or differentiated prices. [T1:W17]\n\n---\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Demand from adjacent and distant buyers can strengthen incentives for production and investment within Indonesia. However, domestic consumption—especially biofuel use—also generates substantial demand. The evidence therefore supports analyzing intracoupling, pericoupling, and telecoupling together, rather than assuming exports are the dominant cause of every environmental pressure. Price–planting relationships support a mechanism but do not by themselves identify causation. [T1:W1] [T1:W2] [T1:W4]\n\n- **Spatial tradeoffs:** Importing systems obtain commodities while Indonesian production landscapes bear much of the associated forest, peat, and water burden. Embodied-footprint accounting makes this distribution visible, but it should not imply that all benefits occur abroad or all costs occur in Indonesia: domestic consumers and producers also benefit, and regional smoke can affect neighbouring countries. [T1:1] [T1:4] [T1:W7]\n\n- **Offset:** International sustainability standards can change management within Indonesia, yet improvements inside certified supply bases need not translate into equivalent overall reductions. A reviewed Kalimantan analysis found heterogeneous positive and negative effects outside certified areas and a statistically insignificant combined impact in that particular assessment. These nearby-estate effects are within intracoupling at the chosen national boundary, not automatically pericoupling. [T1:5]\n\n- **Coupling transformations:** Indonesia’s April 28–May 23, 2022 export restrictions temporarily weakened international commodity exchange, illustrating decoupling affecting both adjacent and distant relationships. Lifting the restrictions enabled recoupling, but monthly bilateral data would be needed to determine its timing and completeness. [T1:W3]\n\n## 6. Research Gaps and Suggestions\n\n1. **Confirm the analytical scope.** Which years, products—crude oil, refined products, kernel oil, biodiesel—and sustainability outcomes should the study cover? Is Indonesia the final system boundary, or should provinces, watersheds, or plantation landscapes be separate systems?\n\n2. **Connect domestic and foreign demand to specific production origins.** Link plantations → mills → refineries → domestic buyers/export destinations. Harmonize product definitions and avoid double counting intermediate and processed products. Distinguish annual clearing from historical deforestation exposure and delayed planting on cleared land. [T1:W1] [T1:W5]\n\n3. **Estimate causal contributions rather than correlations alone.** Use plantation/mill panels and carefully designed comparisons around policy changes, such as the 2022 restrictions or biodiesel changes, while accounting for prices, weather, enforcement, and concurrent policies. [T1:W3]\n\n4. **Quantify spillover pathways and attribution.** Combine concession and land-cover data with fire inventories and atmospheric source–receptor modeling to estimate oil-palm-related smoke exposure. Also examine effects beyond certified supply bases rather than measuring certified properties alone. [T1:W7] [T1:5]\n\n5. **Measure distributional outcomes consistently.** Compare independent and tied smallholders, workers, landless households, Indigenous communities, and women. Reconcile differing labour-intensity claims in the supplied sources rather than applying a single national coefficient. [T1:2] [T1:W12] [T1:W14]\n\n6. **Evaluate flow-based governance.** Trace who supplies information, finance, technical assistance, and compliance payments—and who bears costs. Assess ISPO, corporate commitments, and importing-country requirements separately, including whether independent smallholders receive workable support and whether measurable environmental and social outcomes improve. [T1:W17] [T1:W20] [T1:W21]\n\n## 7. Evidence Coverage\n\n**Strongest support:** Documented export destinations and commercial totals come from GAPKI, with Trase corroborating several major markets; the exact 2025 figures nevertheless rest on an industry release. Multiple studies support concerns about forest conversion, delayed conversion, and persistent peat emissions, although their periods and accounting boundaries differ. [T1:W1] [T1:W2] [T1:W4] [T1:W5] [T1:W6] The two Rulli extracts are from the same paper, not independent corroboration. [T1:1] [T1:4]\n\n**Limited geographic or causal coverage:** The watershed, restoration, and biogas results concern particular sites and cannot be scaled nationally without additional evidence. Regional haze evidence covers multiple land uses and does not establish export-induced palm-oil impacts. The broad regional outline does not independently establish specific bilateral investment or transboundary water-pollution flows. [T1:W9] [T1:W10] [T1:W11] [T1:W7] [T1:7]\n\n**Policy evidence versus outcomes:** ISPO and EU sources establish legal requirements, not achieved conservation or equitable compliance. Historical RSPO findings cannot be treated as evaluations of the 2025 ISPO reform or later importing-country rules. Trase’s historical exposure indicator must also remain distinct from annual new deforestation. [T1:W20] [T1:W21] [T1:W16] [T1:W1]\n\n**Inferred without direct measurement:** Bilateral payment pathways, importer-side ecological effects, and export-attributable fractions of local damage remain analytical mechanisms or hypotheses—not quantified findings. Malaysia and Singapore are therefore candidate spillover systems for distant palm-oil trade, while their broader smoke exposure is supported. This assessment relies on the supplied excerpts and source summaries, not independently re-examined full papers or primary datasets.",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ Malaysia (MYS): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ Bangladesh (BGD): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ Singapore (SGP) (at sea): PERICOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
    "core_subnational_regions": "Jambi",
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
      "BGD",
      "USA",
      "SGP"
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
        "target": "BGD",
        "direction": "Indonesia → Bangladesh",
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
        "source": "BGD",
        "target": "IDN",
        "direction": "Bangladesh → Indonesia",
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
