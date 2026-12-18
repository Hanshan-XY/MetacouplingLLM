# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "Indonesia’s palm-oil sector involves **all three coupling types**. Following Liu et al. (2013) and Liu (2017), the analysis must connect trade and domestic consumption to the human and natural systems supporting production.\n\n**Scope:** This is a provisional national-scale assessment. The cited studies cover different periods and locations; their results should not be combined as though they describe one year or a single causal estimate.\n\n- **Intracoupling:** Plantation establishment, harvesting, processing, domestic consumption, employment, and environmental change occur within Indonesia. Domestic biodiesel demand is particularly important—not all production-related impacts should be attributed to exports. [T1:W3]\n- **Pericoupling:** Actual palm-product exports connect Indonesia with **Malaysia and India**. GAPKI reports exports to both countries, with shipments increasing to Malaysia and declining to India in 2025. [T1:W3]\n- **Telecoupling:** Exports connect Indonesia with **China, Bangladesh, Pakistan, the European Union, and the United States**, alongside reverse flows of payments and information about sourcing requirements. [T1:W3] [T1:4]\n\n**Boundary decision:** Here, adjacency includes the shared maritime boundaries identified in the supplied country-pair database. Thus, **India is classified as pericoupled**, despite being listed as telecoupled in the supplied Rulli et al. summary. [T1:4] This difference reflects operational boundaries, not disagreement about whether trade occurs. Other neighboring countries are not included without evidence of actual flows.\n\nThe principal category among Liu et al.’s 14 categories is **trade**. Foreign investment and transnational land transfer may also matter, but their origins, destinations, and contractual arrangements require additional evidence.",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia’s palm-oil production, processing, and domestic consumption system",
        "human_subsystem": "Independent and scheme smallholders, plantation workers, customary landholders, plantation companies, mills, refineries, domestic food and biofuel industries, consumers, and national and subnational authorities.",
        "natural_subsystem": "Oil palms, remaining forests, peatlands, mineral soils, biodiversity, groundwater, rivers, and associated watersheds.",
        "geographic_scope": "Indonesia nationally, with major production landscapes in Sumatra and Kalimantan and additional governance and environmental concerns in Papua. [T1:2] [T1:W20]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Plantations → mills → refineries → domestic users or Indonesian export ports.",
        "description": "Fresh fruit bunches, crude palm oil, palm-kernel products, and processed derivatives. Movement up to the national border remains intracoupling, even when the eventual consumer is abroad. [T1:2] [T1:W3]"
      },
      {
        "category": "matter",
        "direction": "Fertilizer applications and processing facilities → soils, drainage systems, wastewater ponds, and receiving waters.",
        "description": "Nutrients and processing residues. Their environmental consequences depend on soil, management, plantation age, and hydrological conditions. [T1:W7] [T1:W10] [T1:W11]"
      },
      {
        "category": "capital",
        "direction": "Domestic buyers and mills → growers; employers → workers; retained earnings → plantation and processing investment.",
        "description": "Crop payments, wages, and investment. Agricultural labor returns are an identified channel through which historical expansion affected household expenditure and poverty; reinvestment amounts are not provided. [T1:W2]"
      },
      {
        "category": "energy",
        "direction": "Indonesian biodiesel producers → domestic fuel users.",
        "description": "Chemical energy supplied through palm-based fuels. GAPKI reports **12.704 million tonnes of palm oil used for biodiesel in 2025**; this is a feedstock mass, not an energy measurement. [T1:W3]"
      },
      {
        "category": "information",
        "direction": "Extension providers, regulators, and certification bodies ↔ growers and processors.",
        "description": "Agronomic advice, legal requirements, production records, and compliance information. Improved agronomy has demonstrated productivity benefits, while national certification rules create additional information requirements. [T1:W13] [T1:W21]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders, workers, and customary landholders**",
        "description": "Make production and livelihood decisions, supply labor, negotiate land access, and experience unequal benefits and costs."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, mills, refineries, and domestic buyers**",
        "description": "Determine sourcing, investment, processing, and land-management practices."
      },
      {
        "level": "governments / policymakers",
        "name": "**National ministries and subnational authorities**",
        "description": "Shape permits, land allocation, biodiesel demand, labor protection, and environmental enforcement."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Farmer organizations, certification bodies, researchers, and rights organizations**",
        "description": "Provide collective representation, assistance, monitoring, and accountability."
      },
      {
        "level": "non-human agents",
        "name": "**Oil palms**",
        "description": "Nutrient uptake and age-dependent carbon exchange actively mediate water-quality and carbon-budget outcomes. Palm oil itself, however, is a **matter flow**, not an organism flow. [T1:W6] [T1:W11]"
      }
    ],
    "causes": {
      "economic": [
        "Expected returns, commodity prices, livelihood opportunities, and domestic demand influence planting and management decisions. National satellite analysis found lower prices associated with less industrial expansion and forest loss. [T1:W4]"
      ],
      "political / institutional": [
        "Land-tenure arrangements, licensing, enforcement, and recognition of customary rights influence where expansion occurs and who benefits. [T1:W15] [T1:W20]",
        "Presidential Regulation 16/2025 extends Indonesia’s sustainable palm-oil certification framework across plantations, downstream industries, and palm-based bioenergy. [T1:W21]"
      ],
      "ecological / biological": [
        "Oil palm’s high oil yield per unit area helps explain its economic attractiveness relative to other oil crops. This does not make conversion of natural forest environmentally benign. [T1:W5]"
      ],
      "technological / infrastructural": [
        "Milling and refining capacity, plantation management, and access to agronomic support influence production. A four-year smallholder study found substantial yield and profit improvements from better management. [T1:2] [T1:W13]"
      ],
      "hydrological": [
        "Peat drainage and water management affect cultivation conditions, fire susceptibility, and environmental costs. [T1:W8]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Historical expansion contributed to poverty reduction, higher household expenditure, and increased public revenues, although these findings concern particular historical conditions rather than guaranteed benefits from every plantation. [T1:W2]",
        "**Participating smallholders:** Improved management increased fresh-fruit-bunch yields by approximately 40% and profits by approximately 20% in the fields studied. These results do not establish that higher yields automatically prevent expansion. [T1:W13]"
      ],
      "ecological / biological": [
        "**Indonesian production landscapes:** Expansion has caused forest loss, fragmentation, and habitat degradation. One national mapping study found that approximately **32% of old-growth forest loss during 2001–2019 ultimately became oil-palm plantations**—not that palm oil caused all Indonesian deforestation. [T1:W4]",
        "**Existing Sumatran plantations:** Experimental tree islands improved biodiversity and ecosystem functioning without reducing yield at the landscape scale studied. They do not substitute for protecting remaining forests. [T1:W12]"
      ],
      "cultural / social / demographic": [
        "**Some Jambi smallholder households:** Oil-palm cultivation was associated with improved diets, assets, and education expenditure. [T1:W14]",
        "**Investigated Indigenous communities and workers:** Other evidence documents customary-resource losses, inadequate consultation and compensation, gendered burdens, chemical exposure, and insecure employment. Aggregate income gains therefore conceal important distributional differences. [T1:W15] [T1:W16]"
      ],
      "hydrological": [
        "**Kais watershed, West Papua:** Modeling linked plantation conversion to increased runoff and nutrient loads. [T1:W10]",
        "**Monitored mature Sumatran plantations:** Baseflow monitoring found low nutrient concentrations and no eutrophication contribution under the conditions studied. Water impacts should therefore be differentiated by location, development stage, management, and sampling conditions. [T1:W11]"
      ],
      "climatic / atmospheric": [
        "**Indonesia, with consequences beyond its borders:** Forest conversion, drained peat, fires, and mill wastewater contribute emissions. Declining new clearing does not eliminate emissions from already cultivated peat or processing operations. [T1:W1] [T1:W7]",
        "**Domestic biodiesel system:** Climate performance depends strongly on land-use history and plantation rotation; forest-conversion-based first rotations did not provide greenhouse-gas savings in the assessed scenarios. [T1:W6]"
      ],
      "geological / geomorphological": [
        "**Kais watershed:** Modeled sediment yield increased by 16.9% after plantation establishment. This is a watershed-specific modeled result, not a national erosion estimate. [T1:W10]"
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
        "name": "Indonesia — export payments",
        "human_subsystem": "Growers, mills, refiners, exporters, workers, and trade authorities.",
        "natural_subsystem": "Plantation landscapes, forests, peatlands, soils, and watersheds supporting exported production.",
        "geographic_scope": "Indonesia nationally."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Malaysia — palm products"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Malaysia — commercial payments",
        "human_subsystem": "Importers, processors, traders, industrial users, and regulators.",
        "natural_subsystem": "Malaysian oil-palm landscapes, remaining forests, peatlands, and water resources; consequences of importing rather than producing additional oil are unmeasured here.",
        "geographic_scope": "Malaysia, including the shared land boundary on Borneo."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm products"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — commercial payments",
        "human_subsystem": "Importers, refiners, manufacturers, consumers, and trade authorities.",
        "natural_subsystem": "Domestic oilseed cropland, soils, and water resources potentially affected by sourcing decisions.",
        "geographic_scope": "India, including maritime adjacency through the Andaman and Nicobar Islands.",
        "actual_product_flows_to_both_countries_are_supported_by_gapki’s_trade_reporting._[t1": "W3]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → Malaysia and India.",
        "description": "Palm products. Reported 2025 exports increased to Malaysia and decreased to India; bilateral tonnages are not supplied in the available summary. [T1:W3]"
      },
      {
        "category": "capital",
        "direction": "Purchasing firms associated with Malaysian and Indian trade → Indonesian sellers, potentially through intermediaries.",
        "description": "Commercial payments; bilateral values, settlement locations, and producer shares require financial and customs data."
      },
      {
        "category": "matter",
        "direction": "Indonesian production → Malaysian and Indian consumption, through products’ embodied-resource accounts.",
        "description": "Virtual-water footprints can connect consumption to Indonesian water use and pollution. These are accounting relationships: a grey-water footprint is a potential dilution requirement, not a volume of polluted water physically shipped abroad. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian growers and workers; importing-country consumers**",
        "description": "Participate in production and consumption decisions."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian exporters and Malaysian and Indian buyers**",
        "description": "Determine procurement, contracts, processing, and product destinations."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian, Malaysian, and Indian authorities**",
        "description": "Influence market access, product requirements, and the balance between domestic use and trade."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Certification and producer-support organizations**",
        "description": "Potentially influence these routes, although bilateral certification coverage is not established."
      }
    ],
    "causes": {
      "economic": [
        "Demand for vegetable oils and industrial inputs, relative prices, and commercial sourcing decisions sustain the observed trade. The evidence does not isolate each factor’s bilateral contribution. [T1:W3]"
      ],
      "political / institutional": [
        "Indonesian biodiesel and certification policies can influence product availability and compliance requirements across export routes. Their specific effects on India and Malaysia need testing. [T1:W3] [T1:W21]"
      ],
      "technological / infrastructural": [
        "Processing and transport capacity enable regional exchange. Indonesia’s large processing sector is documented, but the supplied evidence does not identify bilateral logistics constraints or comparative transport costs. [T1:2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Sales generate commercial revenue and support production-linked livelihoods.",
        "**Malaysia and India:** Imports provide inputs for domestic markets and processing. Effects on consumer prices, competing producers, and re-exports remain unquantified. [T1:W3]"
      ],
      "ecological / biological": [
        "**Indonesia:** Demand from adjacent buyers participates in supply chains associated with forest and habitat pressures. The evidence does not allocate observed forest loss separately to either partner. [T1:1]",
        "**Malaysia and India:** Any avoided domestic land conversion is a counterfactual requiring analysis—not an established benefit of importing."
      ],
      "hydrological": [
        "**Indonesia:** Water-use and pollution burdens associated with exported production remain in producing watersheds, despite consumption occurring elsewhere. Bilateral footprint allocation is missing. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia and the wider climate system:** Adjacent-market supply chains carry land-use and processing emissions in their product footprints. Country-specific attribution requires plantation-to-buyer traceability and life-cycle accounting. [T1:1] [T1:W6]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — products and production information"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and sourcing requirements",
        "human_subsystem": "Producers, processors, exporters, workers, communities, and regulators.",
        "natural_subsystem": "Oil-palm landscapes, forests, peatlands, biodiversity, soils, and watersheds.",
        "geographic_scope": "Indonesia, traced where possible to supplying plantations and mills."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — commercial payments",
        "human_subsystem": "Importers, processors, manufacturers, consumers, and authorities.",
        "natural_subsystem": "Domestic agricultural ecosystems, oil-crop land, soils, and water resources potentially affected by sourcing.",
        "geographic_scope": "China’s importing and consumption system."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Bangladesh — products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Bangladesh — commercial payments",
        "human_subsystem": "Importers, processors, distributors, consumers, and authorities.",
        "natural_subsystem": "Agricultural land, freshwater resources, and environments potentially affected by processing or alternative oil production.",
        "geographic_scope": "Bangladesh."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — commercial payments",
        "human_subsystem": "Importers, manufacturers, distributors, consumers, and authorities.",
        "natural_subsystem": "Oil-crop agricultural ecosystems, soils, and water resources.",
        "geographic_scope": "Pakistan."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — products and traceability information"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments and regulatory requirements",
        "human_subsystem": "Importers, manufacturers, consumers, regulators, and certification-related organizations.",
        "natural_subsystem": "Agricultural ecosystems and resources relevant to alternative vegetable-oil supply, alongside the climate consequences of consumption.",
        "geographic_scope": "EU member-state markets—not Europe as a whole."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States — products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States — commercial payments and relevant policy signals",
        "human_subsystem": "Importers, manufacturers, consumers, and policymakers.",
        "natural_subsystem": "Vegetable-oil-producing agroecosystems, soils, and freshwater resources potentially affected by substitution.",
        "geographic_scope": "United States markets."
      },
      {
        "role": "spillover",
        "name": "Malaysia — candidate indirect effects of Indonesia–distant-market interactions",
        "human_subsystem": "Malaysian growers, workers, refiners, exporters, and regulators that could respond to changes in competitors’ market access.",
        "natural_subsystem": "Malaysian plantation landscapes, remaining forests, peatlands, and water resources.",
        "geographic_scope": "Malaysia, with production responses potentially occurring in Peninsular Malaysia, Sabah, or Sarawak.",
        "description": "Malaysia’s **direct buyer role is documented**, but its indirect response to a particular Indonesia–EU or Indonesia–China interaction remains a hypothesis. Market modeling supports examining such responses; it does not establish that observed Malaysian export or production changes were caused by a specific Indonesian trade restriction. [T1:W3] [T1:W23] A spillover system need not itself be distant from Indonesia."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Bangladesh, Pakistan, EU, and United States.",
        "description": "Palm oil and derivatives. GAPKI reports total, all-destination exports of **32.343 million tonnes in 2025**; this includes adjacent markets and must not be treated as a telecoupling-only total. [T1:W3]"
      },
      {
        "category": "capital",
        "direction": "Overseas purchasing firms → Indonesian sellers, potentially through trading and financial intermediaries.",
        "description": "Export payments. Reported all-destination export earnings were **US$35.87 billion in 2025**; bilateral financial routes and distribution among producers, processors, and traders are unavailable. [T1:W3]"
      },
      {
        "category": "information",
        "direction": "Foreign regulators, buyers, and standards organizations → Indonesian suppliers; production plots and suppliers → buyers and oversight systems.",
        "description": "Sourcing standards, certification information, geographic coordinates, and due-diligence documentation. EU rules require plot-level traceability; requirements should not be confused with demonstrated environmental outcomes. [T1:W22]"
      },
      {
        "category": "matter",
        "direction": "Indonesian production → distant consumption through embodied-resource accounting.",
        "description": "Virtual-water and pollution footprints associated with products. Production emissions are likewise attributed through carbon accounts, but CO₂ is not physically shipped inside palm oil as an exported pollutant. [T1:1] [T1:4]"
      },
      {
        "category": "information",
        "direction": "Changes in international sourcing and prices → Malaysian market participants.",
        "description": "A candidate mechanism transmitting indirect effects to Malaysia; its magnitude and consequences require empirical testing. [T1:W23]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indonesian producers and workers; distant consumers**",
        "description": "Supply production and labor or influence final demand."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Exporters, international traders, importing manufacturers, and retailers**",
        "description": "Coordinate sourcing, contracts, processing, and market access."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesia and importing-country authorities**",
        "description": "Establish production, energy, trade, and environmental rules."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, certification bodies, researchers, and civil-society organizations**",
        "description": "Develop standards, assess compliance, support growers, and scrutinize impacts."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Malaysian producers and exporters**",
        "description": "Candidate responders to redirected demand—not demonstrated beneficiaries of any particular restriction."
      }
    ],
    "causes": {
      "economic": [
        "International food, consumer-product, and biofuel demand connects consumption with Indonesian production incentives. [T1:4]"
      ],
      "political / institutional": [
        "Historical foreign renewable-energy policies helped stimulate demand, while more recent EU measures impose sustainability conditions or restrict particular biofuel pathways. These are different mechanisms and must be analyzed by period. [T1:4] [T1:W22] [T1:W24]"
      ],
      "technological / infrastructural": [
        "Processing capacity and international logistics enable trade; geospatial traceability and monitoring systems increasingly condition access to regulated markets. [T1:2] [T1:W22]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Exports generate earnings and production-linked employment, but aggregate revenue does not establish equitable benefit distribution. [T1:W3]",
        "**Distant importing systems:** Imports supply manufacturing and consumption; net welfare effects require prices and substitution counterfactuals.",
        "**Malaysia, candidate spillover system:** Changes in competitors’ market access could alter sales and investment incentives. The direction and magnitude are not established. [T1:W23]"
      ],
      "ecological / biological": [
        "**Indonesia:** Export demand connects distant consumption to forest conversion and fragmentation. [T1:1]",
        "**Certified Indonesian plantations:** RSPO certification was associated with a 33% reduction in deforestation in the analyzed comparison, but certified plantations contained little remaining forest, limiting aggregate conservation reach. [T1:W17]",
        "**Malaysia, candidate spillover system:** Any resulting change in plantation expansion or forest pressure requires direct investigation rather than inference from its producer status."
      ],
      "hydrological": [
        "**Indonesian supplying watersheds:** Water use and fertilizer-related pollution can be attributed to distant consumption, while physical burdens remain locally concentrated. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia and importing-country climate objectives:** Land-use emissions can undermine intended biofuel benefits. One Indonesian life-cycle study found no savings for assessed first rotations following forest conversion, but substantially better performance for subsequent rotations. These findings cannot be generalized to every plantation. [T1:W6]",
        "**Indonesian certified plantations:** The cited certification study detected no causal reduction in peatland forest clearing or active fires. [T1:W17]"
      ],
      "cultural / social / demographic": [
        "**Indonesian smallholders and villages:** Certification can impose financial, organizational, and legal barriers. Welfare outcomes also depend on prior livelihood systems; certification did not benefit all village types equally. [T1:W18] [T1:W19]"
      ],
      "political / institutional": [
        "**Indonesia and EU:** Sustainability-related biofuel measures generated a formal WTO dispute. The record distinguishes legitimate environmental objectives from discriminatory implementation; this should not be interpreted as blanket approval or rejection of palm-oil sustainability regulation. [T1:W24]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Sales to adjacent and distant markets can strengthen within-Indonesia incentives to produce, process, and invest. Domestic biodiesel demand adds another source of demand. Price–expansion associations support investigating this relationship, but the available evidence does not quantify how much additional clearing each market caused. [T1:W3] [T1:W4]",
    "**Spatial tradeoffs:** Export earnings and access to vegetable oils coexist with locally concentrated forest, water, land-rights, and labor costs. Benefits to importing consumers, companies, or some Indonesian households do not imply equivalent benefits for customary landholders or workers in the same production landscapes. [T1:1] [T1:W2] [T1:W15]",
    "**Displacement:** Restrictions in one distant market may redirect sales toward other distant markets, adjacent buyers, or domestic uses rather than proportionately reducing production. The supplied synthesis and market modeling support examining this mechanism, but changing destination shares alone cannot demonstrate that restrictions caused it. [T1:8] [T1:W23]",
    "**Spillover effects:** International certification can influence forest clearing beyond certified production units. A review reports opposing positive and negative effects in Kalimantan, with an insignificant net total effect in the study summarized. With Indonesia as the focal national system, these are within-country consequences of international certification—not automatically pericoupling merely because plantations are geographically close. [T1:5]"
  ],
  "research_gaps": [
    "**Build a harmonized flow inventory.** Separate crude palm oil, kernel oil, processed oils, oleochemicals, and biodiesel; match production, domestic use, exports, re-exports, and payments for the same years. Trace destinations back to mills and plantations rather than allocating national impacts uniformly.",
    "**Distinguish attribution from causation.** Product footprints allocate environmental burdens to consumption; they do not establish how much clearing would disappear without a particular buyer. Combine spatial production data with prices, policy changes, permits, and appropriate comparison groups.",
    "**Test indirect effects and boundary sensitivity.** Investigate Malaysia’s possible competitive response, effects outside certified supply bases, and substitution toward other vegetable oils. Test whether conclusions change under national versus provincial or plantation-scale boundaries, including India’s adjacency classification. [T1:5] [T1:W5]",
    "**Measure who gains and who bears costs.** Disaggregate outcomes by independent versus scheme smallholders, workers, customary landholders, gender, tenure security, and prior livelihood system. Track certification expenses, land access, wages, health, food security, and benefit sharing. [T1:W15] [T1:W18] [T1:W19]",
    "**Complete environmental accounting.** Include plantation age, previous land cover, peat drainage, fires, mill methane, and transport in emissions assessments. Monitor water across establishment stages, soils, and storm conditions rather than generalizing from one watershed or baseflow study. [T1:W6] [T1:W7] [T1:W10] [T1:W11]"
  ],
  "evidence_coverage_note": "**Strongest grounding:** The link between Indonesian production, international demand, and environmental pressures is supported by Rulli et al.’s supplied passages and independent national forest-change evidence. [T1:1] [T1:4] [T1:W4] Emissions mechanisms have additional support from plantation life-cycle and mill-methane studies. [T1:W6] [T1:W7] Multiple passages from Rulli et al. remain evidence from one paper, not independent corroboration.\n\n**Context-dependent evidence:** Welfare, certification, and water outcomes vary across populations, methods, and conditions. Positive household findings do not invalidate documented rights violations, while mature-plantation baseflow observations do not invalidate modeled impacts of forest conversion elsewhere. [T1:W14] [T1:W15] [T1:W10] [T1:W11] Certification evidence likewise distinguishes local forest outcomes, broader effects, and heterogeneous welfare consequences. [T1:5] [T1:W17] [T1:W18]\n\n**Limited bilateral evidence:** The clearest supplied destination evidence comes from one industry source, which reports trade directions and aggregate totals but not all bilateral quantities. [T1:W3] The generic regional passage does not independently establish every neighboring-country flow or investment relationship. [T1:7]\n\n**Inferred rather than directly demonstrated:** Financial settlement routes, importing-country land and water benefits, and Malaysia’s response to particular Indonesian trade changes remain analytical propositions. The market model supports testing indirect responses, not treating them as observed outcomes. [T1:W23] Similarly, EU regulatory documentation establishes requirements, not measured post-implementation reductions in Indonesian deforestation. [T1:W22]",
  "raw_text": "## 1. Coupling Classification\n\nIndonesia’s palm-oil sector involves **all three coupling types**. Following Liu et al. (2013) and Liu (2017), the analysis must connect trade and domestic consumption to the human and natural systems supporting production.\n\n**Scope:** This is a provisional national-scale assessment. The cited studies cover different periods and locations; their results should not be combined as though they describe one year or a single causal estimate.\n\n- **Intracoupling:** Plantation establishment, harvesting, processing, domestic consumption, employment, and environmental change occur within Indonesia. Domestic biodiesel demand is particularly important—not all production-related impacts should be attributed to exports. [T1:W3]\n- **Pericoupling:** Actual palm-product exports connect Indonesia with **Malaysia and India**. GAPKI reports exports to both countries, with shipments increasing to Malaysia and declining to India in 2025. [T1:W3]\n- **Telecoupling:** Exports connect Indonesia with **China, Bangladesh, Pakistan, the European Union, and the United States**, alongside reverse flows of payments and information about sourcing requirements. [T1:W3] [T1:4]\n\n**Boundary decision:** Here, adjacency includes the shared maritime boundaries identified in the supplied country-pair database. Thus, **India is classified as pericoupled**, despite being listed as telecoupled in the supplied Rulli et al. summary. [T1:4] This difference reflects operational boundaries, not disagreement about whether trade occurs. Other neighboring countries are not included without evidence of actual flows.\n\nThe principal category among Liu et al.’s 14 categories is **trade**. Foreign investment and transnational land transfer may also matter, but their origins, destinations, and contractual arrangements require additional evidence.\n\n## 2. Intracoupling Analysis — Within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System: Indonesia’s palm-oil production, processing, and domestic consumption system**\n\n- **Human subsystem:** Independent and scheme smallholders, plantation workers, customary landholders, plantation companies, mills, refineries, domestic food and biofuel industries, consumers, and national and subnational authorities.\n- **Natural subsystem:** Oil palms, remaining forests, peatlands, mineral soils, biodiversity, groundwater, rivers, and associated watersheds.\n- **Geographic scope:** Indonesia nationally, with major production landscapes in Sumatra and Kalimantan and additional governance and environmental concerns in Papua. [T1:2] [T1:W20]\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Plantations → mills → refineries → domestic users or Indonesian export ports.\n- **Description:** Fresh fruit bunches, crude palm oil, palm-kernel products, and processed derivatives. Movement up to the national border remains intracoupling, even when the eventual consumer is abroad. [T1:2] [T1:W3]\n\n**Matter Flow**\n- **Direction:** Fertilizer applications and processing facilities → soils, drainage systems, wastewater ponds, and receiving waters.\n- **Description:** Nutrients and processing residues. Their environmental consequences depend on soil, management, plantation age, and hydrological conditions. [T1:W7] [T1:W10] [T1:W11]\n\n**Capital Flow**\n- **Direction:** Domestic buyers and mills → growers; employers → workers; retained earnings → plantation and processing investment.\n- **Description:** Crop payments, wages, and investment. Agricultural labor returns are an identified channel through which historical expansion affected household expenditure and poverty; reinvestment amounts are not provided. [T1:W2]\n\n**Energy Flow**\n- **Direction:** Indonesian biodiesel producers → domestic fuel users.\n- **Description:** Chemical energy supplied through palm-based fuels. GAPKI reports **12.704 million tonnes of palm oil used for biodiesel in 2025**; this is a feedstock mass, not an energy measurement. [T1:W3]\n\n**Information Flow**\n- **Direction:** Extension providers, regulators, and certification bodies ↔ growers and processors.\n- **Description:** Agronomic advice, legal requirements, production records, and compliance information. Improved agronomy has demonstrated productivity benefits, while national certification rules create additional information requirements. [T1:W13] [T1:W21]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders, workers, and customary landholders:** Make production and livelihood decisions, supply labor, negotiate land access, and experience unequal benefits and costs.\n- [Firms / traders / corporations] **Plantation companies, mills, refineries, and domestic buyers:** Determine sourcing, investment, processing, and land-management practices.\n- [Governments / policymakers] **National ministries and subnational authorities:** Shape permits, land allocation, biodiesel demand, labor protection, and environmental enforcement.\n- [Organizations / NGOs] **Farmer organizations, certification bodies, researchers, and rights organizations:** Provide collective representation, assistance, monitoring, and accountability.\n- [Non-human agents] **Oil palms:** Nutrient uptake and age-dependent carbon exchange actively mediate water-quality and carbon-budget outcomes. Palm oil itself, however, is a **matter flow**, not an organism flow. [T1:W6] [T1:W11]\n\n### 2.4 Causes\n\n**Economic**\n- Expected returns, commodity prices, livelihood opportunities, and domestic demand influence planting and management decisions. National satellite analysis found lower prices associated with less industrial expansion and forest loss. [T1:W4]\n\n**Political / Institutional**\n- Land-tenure arrangements, licensing, enforcement, and recognition of customary rights influence where expansion occurs and who benefits. [T1:W15] [T1:W20]\n- Presidential Regulation 16/2025 extends Indonesia’s sustainable palm-oil certification framework across plantations, downstream industries, and palm-based bioenergy. [T1:W21]\n\n**Ecological / Biological**\n- Oil palm’s high oil yield per unit area helps explain its economic attractiveness relative to other oil crops. This does not make conversion of natural forest environmentally benign. [T1:W5]\n\n**Technological / Infrastructural**\n- Milling and refining capacity, plantation management, and access to agronomic support influence production. A four-year smallholder study found substantial yield and profit improvements from better management. [T1:2] [T1:W13]\n\n**Hydrological**\n- Peat drainage and water management affect cultivation conditions, fire susceptibility, and environmental costs. [T1:W8]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia:** Historical expansion contributed to poverty reduction, higher household expenditure, and increased public revenues, although these findings concern particular historical conditions rather than guaranteed benefits from every plantation. [T1:W2]\n- **Participating smallholders:** Improved management increased fresh-fruit-bunch yields by approximately 40% and profits by approximately 20% in the fields studied. These results do not establish that higher yields automatically prevent expansion. [T1:W13]\n\n**Ecological / Biological**\n- **Indonesian production landscapes:** Expansion has caused forest loss, fragmentation, and habitat degradation. One national mapping study found that approximately **32% of old-growth forest loss during 2001–2019 ultimately became oil-palm plantations**—not that palm oil caused all Indonesian deforestation. [T1:W4]\n- **Existing Sumatran plantations:** Experimental tree islands improved biodiversity and ecosystem functioning without reducing yield at the landscape scale studied. They do not substitute for protecting remaining forests. [T1:W12]\n\n**Cultural / Social / Demographic**\n- **Some Jambi smallholder households:** Oil-palm cultivation was associated with improved diets, assets, and education expenditure. [T1:W14]\n- **Investigated Indigenous communities and workers:** Other evidence documents customary-resource losses, inadequate consultation and compensation, gendered burdens, chemical exposure, and insecure employment. Aggregate income gains therefore conceal important distributional differences. [T1:W15] [T1:W16]\n\n**Hydrological**\n- **Kais watershed, West Papua:** Modeling linked plantation conversion to increased runoff and nutrient loads. [T1:W10]\n- **Monitored mature Sumatran plantations:** Baseflow monitoring found low nutrient concentrations and no eutrophication contribution under the conditions studied. Water impacts should therefore be differentiated by location, development stage, management, and sampling conditions. [T1:W11]\n\n**Climatic / Atmospheric**\n- **Indonesia, with consequences beyond its borders:** Forest conversion, drained peat, fires, and mill wastewater contribute emissions. Declining new clearing does not eliminate emissions from already cultivated peat or processing operations. [T1:W1] [T1:W7]\n- **Domestic biodiesel system:** Climate performance depends strongly on land-use history and plantation rotation; forest-conversion-based first rotations did not provide greenhouse-gas savings in the assessed scenarios. [T1:W6]\n\n**Geological / Geomorphological**\n- **Kais watershed:** Modeled sediment yield increased by 16.9% after plantation establishment. This is a watershed-specific modeled result, not a national erosion estimate. [T1:W10]\n\n## 3. Pericoupling Analysis — Adjacent Systems\n\n### 3.1 Systems Identification\n\nProduct and payment roles differ. Payment directions below are expected counterparts of commercial trade; actual settlement routes and financial intermediaries have not been mapped.\n\n**Sending System (adjacent): Indonesia — palm products**\n**Receiving System (adjacent): Indonesia — export payments**\n\n- **Human subsystem:** Growers, mills, refiners, exporters, workers, and trade authorities.\n- **Natural subsystem:** Plantation landscapes, forests, peatlands, soils, and watersheds supporting exported production.\n- **Geographic scope:** Indonesia nationally.\n\n**Receiving System (adjacent): Malaysia — palm products**\n**Sending System (adjacent): Malaysia — commercial payments**\n\n- **Human subsystem:** Importers, processors, traders, industrial users, and regulators.\n- **Natural subsystem:** Malaysian oil-palm landscapes, remaining forests, peatlands, and water resources; consequences of importing rather than producing additional oil are unmeasured here.\n- **Geographic scope:** Malaysia, including the shared land boundary on Borneo.\n\n**Receiving System (adjacent): India — palm products**\n**Sending System (adjacent): India — commercial payments**\n\n- **Human subsystem:** Importers, refiners, manufacturers, consumers, and trade authorities.\n- **Natural subsystem:** Domestic oilseed cropland, soils, and water resources potentially affected by sourcing decisions.\n- **Geographic scope:** India, including maritime adjacency through the Andaman and Nicobar Islands.\n\nActual product flows to both countries are supported by GAPKI’s trade reporting. [T1:W3]\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → Malaysia and India.\n- **Description:** Palm products. Reported 2025 exports increased to Malaysia and decreased to India; bilateral tonnages are not supplied in the available summary. [T1:W3]\n\n**Capital Flow**\n- **Direction:** Purchasing firms associated with Malaysian and Indian trade → Indonesian sellers, potentially through intermediaries.\n- **Description:** Commercial payments; bilateral values, settlement locations, and producer shares require financial and customs data.\n\n**Matter Flow**\n- **Direction:** Indonesian production → Malaysian and Indian consumption, through products’ embodied-resource accounts.\n- **Description:** Virtual-water footprints can connect consumption to Indonesian water use and pollution. These are accounting relationships: a grey-water footprint is a potential dilution requirement, not a volume of polluted water physically shipped abroad. [T1:1] [T1:4]\n\n### 3.3 Agents\n\n- [Individuals / households] **Indonesian growers and workers; importing-country consumers:** Participate in production and consumption decisions.\n- [Firms / traders / corporations] **Indonesian exporters and Malaysian and Indian buyers:** Determine procurement, contracts, processing, and product destinations.\n- [Governments / policymakers] **Indonesian, Malaysian, and Indian authorities:** Influence market access, product requirements, and the balance between domestic use and trade.\n- [Organizations / NGOs] **Certification and producer-support organizations:** Potentially influence these routes, although bilateral certification coverage is not established.\n\n### 3.4 Causes\n\n**Economic**\n- Demand for vegetable oils and industrial inputs, relative prices, and commercial sourcing decisions sustain the observed trade. The evidence does not isolate each factor’s bilateral contribution. [T1:W3]\n\n**Political / Institutional**\n- Indonesian biodiesel and certification policies can influence product availability and compliance requirements across export routes. Their specific effects on India and Malaysia need testing. [T1:W3] [T1:W21]\n\n**Technological / Infrastructural**\n- Processing and transport capacity enable regional exchange. Indonesia’s large processing sector is documented, but the supplied evidence does not identify bilateral logistics constraints or comparative transport costs. [T1:2]\n\n### 3.5 Effects\n\nThese are route-specific perspectives on production impacts, **not additional impacts to add to Indonesia’s national totals**.\n\n**Economic**\n- **Indonesia:** Sales generate commercial revenue and support production-linked livelihoods.\n- **Malaysia and India:** Imports provide inputs for domestic markets and processing. Effects on consumer prices, competing producers, and re-exports remain unquantified. [T1:W3]\n\n**Ecological / Biological**\n- **Indonesia:** Demand from adjacent buyers participates in supply chains associated with forest and habitat pressures. The evidence does not allocate observed forest loss separately to either partner. [T1:1]\n- **Malaysia and India:** Any avoided domestic land conversion is a counterfactual requiring analysis—not an established benefit of importing.\n\n**Hydrological**\n- **Indonesia:** Water-use and pollution burdens associated with exported production remain in producing watersheds, despite consumption occurring elsewhere. Bilateral footprint allocation is missing. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia and the wider climate system:** Adjacent-market supply chains carry land-use and processing emissions in their product footprints. Country-specific attribution requires plantation-to-buyer traceability and life-cycle accounting. [T1:1] [T1:W6]\n\n## 4. Telecoupling Analysis — Distant Systems\n\n### 4.1 Systems Identification\n\nThe following export destinations are documented. Their natural subsystems identify what a complete CHANS analysis should investigate; trade records alone do not demonstrate land or water savings in importing countries. [T1:W3]\n\n**Sending System (distant): Indonesia — products and production information**\n**Receiving System (distant): Indonesia — payments and sourcing requirements**\n\n- **Human subsystem:** Producers, processors, exporters, workers, communities, and regulators.\n- **Natural subsystem:** Oil-palm landscapes, forests, peatlands, biodiversity, soils, and watersheds.\n- **Geographic scope:** Indonesia, traced where possible to supplying plantations and mills.\n\n**Receiving System (distant): China — products**\n**Sending System (distant): China — commercial payments**\n\n- **Human subsystem:** Importers, processors, manufacturers, consumers, and authorities.\n- **Natural subsystem:** Domestic agricultural ecosystems, oil-crop land, soils, and water resources potentially affected by sourcing.\n- **Geographic scope:** China’s importing and consumption system.\n\n**Receiving System (distant): Bangladesh — products**\n**Sending System (distant): Bangladesh — commercial payments**\n\n- **Human subsystem:** Importers, processors, distributors, consumers, and authorities.\n- **Natural subsystem:** Agricultural land, freshwater resources, and environments potentially affected by processing or alternative oil production.\n- **Geographic scope:** Bangladesh.\n\n**Receiving System (distant): Pakistan — products**\n**Sending System (distant): Pakistan — commercial payments**\n\n- **Human subsystem:** Importers, manufacturers, distributors, consumers, and authorities.\n- **Natural subsystem:** Oil-crop agricultural ecosystems, soils, and water resources.\n- **Geographic scope:** Pakistan.\n\n**Receiving System (distant): European Union — products and traceability information**\n**Sending System (distant): European Union — payments and regulatory requirements**\n\n- **Human subsystem:** Importers, manufacturers, consumers, regulators, and certification-related organizations.\n- **Natural subsystem:** Agricultural ecosystems and resources relevant to alternative vegetable-oil supply, alongside the climate consequences of consumption.\n- **Geographic scope:** EU member-state markets—not Europe as a whole.\n\n**Receiving System (distant): United States — products**\n**Sending System (distant): United States — commercial payments and relevant policy signals**\n\n- **Human subsystem:** Importers, manufacturers, consumers, and policymakers.\n- **Natural subsystem:** Vegetable-oil-producing agroecosystems, soils, and freshwater resources potentially affected by substitution.\n- **Geographic scope:** United States markets.\n\n**Spillover System: Malaysia — candidate indirect effects of Indonesia–distant-market interactions**\n\n- **Human subsystem:** Malaysian growers, workers, refiners, exporters, and regulators that could respond to changes in competitors’ market access.\n- **Natural subsystem:** Malaysian plantation landscapes, remaining forests, peatlands, and water resources.\n- **Geographic scope:** Malaysia, with production responses potentially occurring in Peninsular Malaysia, Sabah, or Sarawak.\n\nMalaysia’s **direct buyer role is documented**, but its indirect response to a particular Indonesia–EU or Indonesia–China interaction remains a hypothesis. Market modeling supports examining such responses; it does not establish that observed Malaysian export or production changes were caused by a specific Indonesian trade restriction. [T1:W3] [T1:W23] A spillover system need not itself be distant from Indonesia.\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Bangladesh, Pakistan, EU, and United States.\n- **Description:** Palm oil and derivatives. GAPKI reports total, all-destination exports of **32.343 million tonnes in 2025**; this includes adjacent markets and must not be treated as a telecoupling-only total. [T1:W3]\n\n**Capital Flow**\n- **Direction:** Overseas purchasing firms → Indonesian sellers, potentially through trading and financial intermediaries.\n- **Description:** Export payments. Reported all-destination export earnings were **US$35.87 billion in 2025**; bilateral financial routes and distribution among producers, processors, and traders are unavailable. [T1:W3]\n\n**Information Flow**\n- **Direction:** Foreign regulators, buyers, and standards organizations → Indonesian suppliers; production plots and suppliers → buyers and oversight systems.\n- **Description:** Sourcing standards, certification information, geographic coordinates, and due-diligence documentation. EU rules require plot-level traceability; requirements should not be confused with demonstrated environmental outcomes. [T1:W22]\n\n**Matter Flow**\n- **Direction:** Indonesian production → distant consumption through embodied-resource accounting.\n- **Description:** Virtual-water and pollution footprints associated with products. Production emissions are likewise attributed through carbon accounts, but CO₂ is not physically shipped inside palm oil as an exported pollutant. [T1:1] [T1:4]\n\n**Information Flow**\n- **Direction:** Changes in international sourcing and prices → Malaysian market participants.\n- **Description:** A candidate mechanism transmitting indirect effects to Malaysia; its magnitude and consequences require empirical testing. [T1:W23]\n\n### 4.3 Agents\n\n- [Individuals / households] **Indonesian producers and workers; distant consumers:** Supply production and labor or influence final demand.\n- [Firms / traders / corporations] **Exporters, international traders, importing manufacturers, and retailers:** Coordinate sourcing, contracts, processing, and market access.\n- [Governments / policymakers] **Indonesia and importing-country authorities:** Establish production, energy, trade, and environmental rules.\n- [Organizations / NGOs] **RSPO, certification bodies, researchers, and civil-society organizations:** Develop standards, assess compliance, support growers, and scrutinize impacts.\n- [Firms / traders / corporations] **Malaysian producers and exporters:** Candidate responders to redirected demand—not demonstrated beneficiaries of any particular restriction.\n\n### 4.4 Causes\n\n**Economic**\n- International food, consumer-product, and biofuel demand connects consumption with Indonesian production incentives. [T1:4]\n\n**Political / Institutional**\n- Historical foreign renewable-energy policies helped stimulate demand, while more recent EU measures impose sustainability conditions or restrict particular biofuel pathways. These are different mechanisms and must be analyzed by period. [T1:4] [T1:W22] [T1:W24]\n\n**Technological / Infrastructural**\n- Processing capacity and international logistics enable trade; geospatial traceability and monitoring systems increasingly condition access to regulated markets. [T1:2] [T1:W22]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia:** Exports generate earnings and production-linked employment, but aggregate revenue does not establish equitable benefit distribution. [T1:W3]\n- **Distant importing systems:** Imports supply manufacturing and consumption; net welfare effects require prices and substitution counterfactuals.\n- **Malaysia, candidate spillover system:** Changes in competitors’ market access could alter sales and investment incentives. The direction and magnitude are not established. [T1:W23]\n\n**Ecological / Biological**\n- **Indonesia:** Export demand connects distant consumption to forest conversion and fragmentation. [T1:1]\n- **Certified Indonesian plantations:** RSPO certification was associated with a 33% reduction in deforestation in the analyzed comparison, but certified plantations contained little remaining forest, limiting aggregate conservation reach. [T1:W17]\n- **Malaysia, candidate spillover system:** Any resulting change in plantation expansion or forest pressure requires direct investigation rather than inference from its producer status.\n\n**Hydrological**\n- **Indonesian supplying watersheds:** Water use and fertilizer-related pollution can be attributed to distant consumption, while physical burdens remain locally concentrated. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia and importing-country climate objectives:** Land-use emissions can undermine intended biofuel benefits. One Indonesian life-cycle study found no savings for assessed first rotations following forest conversion, but substantially better performance for subsequent rotations. These findings cannot be generalized to every plantation. [T1:W6]\n- **Indonesian certified plantations:** The cited certification study detected no causal reduction in peatland forest clearing or active fires. [T1:W17]\n\n**Cultural / Social / Demographic**\n- **Indonesian smallholders and villages:** Certification can impose financial, organizational, and legal barriers. Welfare outcomes also depend on prior livelihood systems; certification did not benefit all village types equally. [T1:W18] [T1:W19]\n\n**Political / Institutional**\n- **Indonesia and EU:** Sustainability-related biofuel measures generated a formal WTO dispute. The record distinguishes legitimate environmental objectives from discriminatory implementation; this should not be interpreted as blanket approval or rejection of palm-oil sustainability regulation. [T1:W24]\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Sales to adjacent and distant markets can strengthen within-Indonesia incentives to produce, process, and invest. Domestic biodiesel demand adds another source of demand. Price–expansion associations support investigating this relationship, but the available evidence does not quantify how much additional clearing each market caused. [T1:W3] [T1:W4]\n\n- **Spatial tradeoffs:** Export earnings and access to vegetable oils coexist with locally concentrated forest, water, land-rights, and labor costs. Benefits to importing consumers, companies, or some Indonesian households do not imply equivalent benefits for customary landholders or workers in the same production landscapes. [T1:1] [T1:W2] [T1:W15]\n\n- **Displacement:** Restrictions in one distant market may redirect sales toward other distant markets, adjacent buyers, or domestic uses rather than proportionately reducing production. The supplied synthesis and market modeling support examining this mechanism, but changing destination shares alone cannot demonstrate that restrictions caused it. [T1:8] [T1:W23]\n\n- **Spillover effects:** International certification can influence forest clearing beyond certified production units. A review reports opposing positive and negative effects in Kalimantan, with an insignificant net total effect in the study summarized. With Indonesia as the focal national system, these are within-country consequences of international certification—not automatically pericoupling merely because plantations are geographically close. [T1:5]\n\n## 6. Research Gaps and Suggestions\n\n1. **Build a harmonized flow inventory.** Separate crude palm oil, kernel oil, processed oils, oleochemicals, and biodiesel; match production, domestic use, exports, re-exports, and payments for the same years. Trace destinations back to mills and plantations rather than allocating national impacts uniformly.\n\n2. **Distinguish attribution from causation.** Product footprints allocate environmental burdens to consumption; they do not establish how much clearing would disappear without a particular buyer. Combine spatial production data with prices, policy changes, permits, and appropriate comparison groups.\n\n3. **Test indirect effects and boundary sensitivity.** Investigate Malaysia’s possible competitive response, effects outside certified supply bases, and substitution toward other vegetable oils. Test whether conclusions change under national versus provincial or plantation-scale boundaries, including India’s adjacency classification. [T1:5] [T1:W5]\n\n4. **Measure who gains and who bears costs.** Disaggregate outcomes by independent versus scheme smallholders, workers, customary landholders, gender, tenure security, and prior livelihood system. Track certification expenses, land access, wages, health, food security, and benefit sharing. [T1:W15] [T1:W18] [T1:W19]\n\n5. **Complete environmental accounting.** Include plantation age, previous land cover, peat drainage, fires, mill methane, and transport in emissions assessments. Monitor water across establishment stages, soils, and storm conditions rather than generalizing from one watershed or baseflow study. [T1:W6] [T1:W7] [T1:W10] [T1:W11]\n\n**Governance implication:** Following Liu’s (2023) flow-based governance approach, connect destination-market traceability with producer-side finance, land-rights protection, labor safeguards, peat management, and wastewater control. Certification coverage alone is not a sufficient sustainability outcome.\n\n**Clarifying questions:** Which years will the research cover? Is Indonesia the final focal boundary, or will particular provinces or watersheds be studied? Which outcomes—income, equity, biodiversity, water, or climate—are the main priorities?\n\n## 7. Evidence Coverage\n\n**Strongest grounding:** The link between Indonesian production, international demand, and environmental pressures is supported by Rulli et al.’s supplied passages and independent national forest-change evidence. [T1:1] [T1:4] [T1:W4] Emissions mechanisms have additional support from plantation life-cycle and mill-methane studies. [T1:W6] [T1:W7] Multiple passages from Rulli et al. remain evidence from one paper, not independent corroboration.\n\n**Context-dependent evidence:** Welfare, certification, and water outcomes vary across populations, methods, and conditions. Positive household findings do not invalidate documented rights violations, while mature-plantation baseflow observations do not invalidate modeled impacts of forest conversion elsewhere. [T1:W14] [T1:W15] [T1:W10] [T1:W11] Certification evidence likewise distinguishes local forest outcomes, broader effects, and heterogeneous welfare consequences. [T1:5] [T1:W17] [T1:W18]\n\n**Limited bilateral evidence:** The clearest supplied destination evidence comes from one industry source, which reports trade directions and aggregate totals but not all bilateral quantities. [T1:W3] The generic regional passage does not independently establish every neighboring-country flow or investment relationship. [T1:7]\n\n**Inferred rather than directly demonstrated:** Financial settlement routes, importing-country land and water benefits, and Malaysia’s response to particular Indonesian trade changes remain analytical propositions. The market model supports testing indirect responses, not treating them as observed outcomes. [T1:W23] Similarly, EU regulatory documentation establishes requirements, not measured post-implementation reductions in Indonesian deforestation. [T1:W22]",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ Malaysia (MYS): PERICOUPLED; Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Bangladesh (BGD): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
    "core_subnational_regions": "Jambi, Papua Barat",
    "note": "LLM classification is consistent with the coupling database."
  },
  "map_data": {
    "focal_country": "IDN",
    "adm1_region": null,
    "mentioned_adm1_regions": [
      "IDN033"
    ],
    "receiving_countries": [
      "MYS",
      "IND",
      "CHN",
      "BGD",
      "PAK",
      "USA"
    ],
    "spillover_countries": [],
    "flows": [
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
        "target": "BGD",
        "direction": "Indonesia → Bangladesh",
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
        "source": "MYS",
        "target": "IDN",
        "direction": "Malaysia → Indonesia",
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
        "source": "BGD",
        "target": "IDN",
        "direction": "Bangladesh → Indonesia",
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
