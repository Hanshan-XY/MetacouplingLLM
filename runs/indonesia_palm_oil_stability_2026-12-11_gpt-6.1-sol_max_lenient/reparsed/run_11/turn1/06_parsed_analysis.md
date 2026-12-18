# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "**Working scope:** Indonesia is the focal coupled human and natural system (CHANS). Because no study period or province is specified, this is a national-scale scoping analysis—not a causal estimate for a particular plantation or export shipment.\n\nFollowing Liu (2017), all three coupling types are relevant:\n\n- **Intracoupling:** Plantation establishment, harvesting, milling, domestic consumption, employment, and interactions with forests, peatlands, and watersheds occur within Indonesia. At this national boundary, movements between Indonesian provinces remain intracoupling.\n- **Pericoupling:** Indonesian palm oil exports to **India** connect adjacent national systems under the supplied maritime-adjacency convention. Actual trade is documented; adjacency alone would not establish a coupling. [T1:W3]\n- **Telecoupling:** Palm oil exports connect Indonesia with distant markets, particularly **China, Pakistan, and the European Union**. International sourcing requirements, payments, and policy signals connect these systems in the opposite direction. [T1:4] [T1:W3]\n\n**Classification clarification:** The supplied Rulli summary groups India with telecoupled importers. Here, India is classified as pericoupled because of country-level maritime adjacency; this is an operational boundary choice rather than a disagreement about whether trade occurs. [T1:4]\n\n**Trade** is the principal telecoupling category. Cross-border investment or technology transfer should be added only when specific transactions are identified.\n\nImportantly, **exports are not the sole source of production pressure**. The supplied Trase assessment estimates that domestic consumption represented 53% of Indonesian production in 2024 and accounted for 67% of attributed deforestation exposure. These are supply-chain exposure estimates, not proof that domestic demand caused that percentage of clearing. [T1:W3]\n\n---",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia’s palm oil production, processing, and domestic-consumption system",
        "human_subsystem": "Independent and contract smallholders, plantation workers, plantation companies, traders, mills, refineries, domestic food and biodiesel industries, government agencies, customary communities, and certification institutions.",
        "natural_subsystem": "Oil palm plantations, tropical forests, peatlands, soils, rivers, groundwater, biodiversity, and atmospheric conditions.",
        "geographic_scope": "Indonesia nationally, with distinct production landscapes in Sumatra, Kalimantan, and Papua. Evidence from Jambi or the Kais watershed should not be treated as nationally representative. [T1:2] [T1:W8] [T1:W9]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesian plantations → mills → refineries → domestic consumers or export ports.",
        "description": "Fresh fruit bunches, crude palm oil, palm kernel products, and refined products. Historical processing expansion illustrates the importance of domestic industrial connections within the export supply chain. [T1:2]"
      },
      {
        "category": "matter",
        "direction": "Plantation soils and drainage networks → streams and downstream waters.",
        "description": "Runoff, sediment, and nutrients associated with land conversion and plantation management. These flows are supported by watershed modeling, although their magnitude varies geographically. [T1:W9]"
      },
      {
        "category": "capital",
        "direction": "Domestic buyers and Indonesian exporters → mills, plantations, workers, households, and service providers.",
        "description": "Crop payments, wages, operating expenditure, and reinvestment. Historical evidence identifies agricultural labor earnings and local public spending as important pathways through which expansion affected welfare; a complete financial-flow account is not supplied. [T1:W4]"
      },
      {
        "category": "energy",
        "direction": "Indonesian palm-based biodiesel producers → domestic fuel users.",
        "description": "Chemical energy supplied through biodiesel consumption. Domestic blending policies connect plantation production with Indonesia’s energy system; quantities and mandate levels must be matched to the study period. [T1:8]"
      },
      {
        "category": "information",
        "direction": "Regulators, certification bodies, companies, and extension providers ↔ mills and growers.",
        "description": "Sustainability requirements, production information, traceability records, and management guidance. These connections are uneven: the supplied smallholder study found limited dissemination of corporate zero-deforestation information to independent farmers. [T1:W19] [T1:W23]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders**",
        "description": "Decide whether to plant, replant, intensify, retain alternative crops, or sell land."
      },
      {
        "level": "individuals / households",
        "name": "**Workers and local communities**",
        "description": "Supply labor, negotiate employment, exercise land claims, and experience livelihood and environmental changes."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, intermediaries, mills, and refiners**",
        "description": "Make land, sourcing, processing, employment, and investment decisions."
      },
      {
        "level": "governments / policymakers",
        "name": "**National and subnational authorities**",
        "description": "Govern land allocation, environmental compliance, labor protection, certification, and domestic bioenergy demand."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Certification bodies, farmer organizations, researchers, and rights organizations**",
        "description": "Provide monitoring, collective representation, research, and accountability."
      }
    ],
    "causes": {
      "economic": [
        "Expected returns from domestic and export markets encourage production and processing investment.",
        "Historical evidence associates palm oil prices with industrial plantation expansion and forest loss; this does not establish that prices explain all observed change. [T1:W5]"
      ],
      "political / institutional": [
        "Land-access arrangements, permitting, enforcement, and certification shape where and how production occurs.",
        "Presidential Regulation 16/2025 extends ISPO coverage across plantations, downstream industries, and palm-based bioenergy, with differentiated implementation transitions. These are legal requirements, not demonstrated sustainability improvements. [T1:W23]"
      ],
      "technological / infrastructural": [
        "Milling and refining capacity enable plantation output to enter domestic and international markets. [T1:2]",
        "Agronomic management and replanting influence whether additional output comes from higher yields or expanded area. Modeled land-saving benefits depend on accompanying forest and peatland protection. [T1:W20]"
      ],
      "hydrological": [
        "Peat drainage alters plantation landscapes and increases susceptibility to fire and associated damage. [T1:W12]",
        "Water availability and pollution constrain sustainability locally; the supplied Rulli summary identifies seasonal water scarcity and fertilizer-related pollution pressures. [T1:1]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Historical district-level research identifies poverty reduction, higher household expenditure, increased agricultural labor returns, and greater local public spending alongside oil palm expansion. Benefits are not necessarily distributed equally. [T1:W4]"
      ],
      "ecological / biological": [
        "**Indonesia:** Expansion can replace forests and fragment habitat. A national study estimated that approximately 32% of primary forest lost during 2001–2019 eventually became oil palm plantations; this is not a claim that oil palm caused all Indonesian forest loss. [T1:W5]",
        "**Indonesia:** Jambi field evidence shows that more profitable plantation monocultures generally support less biodiversity and ecosystem multifunctionality than forests or agroforestry. [T1:W8]"
      ],
      "cultural / social / demographic": [
        "**Indonesia:** Employment and infrastructure gains can coexist with insecure work, unequal gender outcomes, land conflict, and loss of customary or subsistence livelihoods.",
        "Investigations document these harms in particular plantations and communities; they do not establish national prevalence. Certification-related poverty benefits also vary with villages’ initial livelihood systems. [T1:W13] [T1:W14] [T1:W17]"
      ],
      "hydrological": [
        "**Indonesia:** Plantation conversion can alter runoff and nutrient transport. In the Kais watershed, modeling estimated 21% higher surface runoff and substantial increases in nitrogen and phosphorus under the plantation landscape. These are watershed-model results, not nationwide measurements. [T1:W9]"
      ],
      "climatic / atmospheric": [
        "**Indonesia:** Land conversion, peat drainage, fire, and mill effluent generate greenhouse gas emissions.",
        "Measured plantation carbon budgets challenge assumptions that palm biodiesel is automatically carbon neutral; satellite and airborne work also confirms methane emissions at some mills. [T1:W10] [T1:W11]"
      ],
      "political / institutional": [
        "**Indonesia:** Expanded certification requirements create new responsibilities for traceability, assessment, and compliance. Whether these changes improve environmental and social outcomes depends on implementation and enforcement. [T1:W23]"
      ]
    }
  },
  "pericoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Indonesia — palm oil",
        "human_subsystem": "Growers, mills, refiners, exporters, and trade authorities.",
        "natural_subsystem": "Plantation landscapes, forests, peatlands, soils, and watersheds supplying production.",
        "geographic_scope": "Indonesia; provincial origins require supply-chain tracing."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm oil",
        "human_subsystem": "Importers, processors, manufacturers, consumers, and trade regulators.",
        "natural_subsystem": "Agricultural land, freshwater, and ecosystems connected to India’s vegetable-oil system; domestic ecological responses to imports are not quantified here.",
        "geographic_scope": "India nationally; shipment destinations and final consumption locations require further disaggregation."
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — trade payments",
        "human_subsystem": "Importers and purchasing firms.",
        "natural_subsystem": "India’s food-system resource base; no specific environmental effect of the payment flow is established.",
        "geographic_scope": "India."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Indonesia — trade payments",
        "human_subsystem": "Exporters, processors, suppliers, workers, and investors receiving or distributing revenue.",
        "natural_subsystem": "Production landscapes potentially affected by subsequent investment decisions.",
        "geographic_scope": "Indonesia."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India.",
        "description": "Palm oil and associated products. India is identified as Indonesia’s largest foreign market in the supplied Trase assessment. Exact bilateral volumes should be obtained for the selected study year. [T1:W3]"
      },
      {
        "category": "capital",
        "direction": "Indian purchasers → Indonesian suppliers.",
        "description": "Payments for traded products. This is an expected commercial counterpart to documented trade, but payment values, ownership destinations, and producer shares are not supplied."
      },
      {
        "category": "matter",
        "direction": "Indonesian production → Indian consumption, through embodied-resource accounting.",
        "description": "Virtual-water and pollution footprints can be assigned to traded palm oil. Associated production emissions and water pollution generally occur at production sites; they are **not physically shipped to India inside the oil**. [T1:1] [T1:4]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Indian consumers and Indonesian growers/workers**",
        "description": "Participate in consumption, production, and livelihood decisions."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indian importers and Indonesian exporters**",
        "description": "Negotiate prices, quantities, sourcing, and delivery."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indian and Indonesian authorities**",
        "description": "Shape market access and production requirements."
      },
      {
        "level": "organizations / NGOs",
        "name": "**Certification and farmer organizations**",
        "description": "Potentially support compliance and producer participation; their India-specific involvement requires documentation."
      }
    ],
    "causes": {
      "economic": [
        "Indian demand and Indonesian supply connect the two vegetable-oil systems. India’s importance as a buyer is directly documented. [T1:W3]"
      ],
      "political / institutional": [
        "Indonesian production and certification requirements shape the conditions under which suppliers participate in trade. The supplied sources do not establish a specific Indian tariff or biofuel policy effect, so none is assumed. [T1:W23]"
      ],
      "technological / infrastructural": [
        "Indonesian milling, refining, and export infrastructure enable regional supply. National processing expansion is documented, but India-specific port routes and logistics are not provided. [T1:2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** The Indian market supports sales opportunities and export revenue, although bilateral income distribution is unmeasured.",
        "**India:** Imports provide vegetable-oil supplies for processors and consumers; effects on affordability require price and consumption data."
      ],
      "ecological / biological": [
        "**Indonesia:** Indian consumption can be assigned a share of production-related land and biodiversity pressures through footprint accounting. The supplied evidence does not identify a causal deforestation effect per additional tonne exported to India. [T1:1] [T1:W6]",
        "**India:** Imports may alter domestic oil-crop production, but land or biodiversity benefits should not be presumed without evidence about substitution."
      ],
      "hydrological": [
        "**Indonesia:** Water use and nutrient pollution associated with production can be attributed partly to Indian demand.",
        "**India:** A virtual-water import does not by itself demonstrate reduced domestic water stress; that requires a counterfactual assessment. [T1:1]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — palm oil",
        "human_subsystem": "Growers, plantation companies, mills, refiners, exporters, and regulators.",
        "natural_subsystem": "Plantations, forests, peatlands, biodiversity, soils, and watersheds.",
        "geographic_scope": "Indonesia, with production origins traced below the national level where possible."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and sourcing requirements",
        "human_subsystem": "Exporters, processors, growers, certification bodies, and government agencies.",
        "natural_subsystem": "Production landscapes affected by investment, compliance, or sourcing changes.",
        "geographic_scope": "Indonesia."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm oil",
        "human_subsystem": "Importers, processors, manufacturers, consumers, and regulators.",
        "natural_subsystem": "Agricultural land, water resources, and ecosystems connected to food and industrial production; domestic responses to imports are not quantified.",
        "geographic_scope": "China. Its role as an export destination is supported by both the literature and supplied trade context. [T1:2] [T1:W3]"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — payments and purchasing signals",
        "human_subsystem": "Importers and purchasing firms.",
        "natural_subsystem": "China’s food-system resource base; no specific environmental consequence of these outward flows is established.",
        "geographic_scope": "China."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm oil",
        "human_subsystem": "Importers, processors, manufacturers, consumers, and regulators.",
        "natural_subsystem": "Agricultural land, freshwater, and ecosystems connected to vegetable-oil consumption and production.",
        "geographic_scope": "Pakistan, identified as a major Indonesian export market. [T1:W3]"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — trade payments",
        "human_subsystem": "Importers and purchasing firms.",
        "natural_subsystem": "Pakistan’s food-system resource base; effects of payment flows are unmeasured.",
        "geographic_scope": "Pakistan."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — palm oil",
        "human_subsystem": "Importers, food and industrial manufacturers, biofuel actors, consumers, and regulatory authorities.",
        "natural_subsystem": "Member States’ croplands, watersheds, forests, and biodiversity potentially affected by changes in vegetable-oil sourcing.",
        "geographic_scope": "EU market, aggregated here but ideally separated by Member State and product use. [T1:4] [T1:W3]"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments and regulatory information",
        "human_subsystem": "Buyers, European institutions, competent authorities, and certification or auditing organizations.",
        "natural_subsystem": "EU ecosystems targeted by wider climate and biodiversity objectives; actual benefits require evaluation.",
        "geographic_scope": "EU institutions and Member States. [T1:W24]"
      },
      {
        "role": "spillover",
        "system_scope": "provisional",
        "name": "Malaysia’s palm oil production landscapes",
        "human_subsystem": "Malaysian growers, plantation workers, processors, and regulators potentially affected by changes in competing Indonesian supply, prices, or buyers’ sourcing.",
        "natural_subsystem": "Existing plantations and remaining forests and peatlands potentially affected if Malaysian production adjusts.",
        "geographic_scope": "Malaysia, including production landscapes in Peninsular Malaysia, Sabah, and Sarawak; no location-specific response is established by the supplied evidence.",
        "description": "Malaysia is a **candidate**, not a demonstrated spillover system. Its proposed role concerns third-party responses to Indonesia–distant-market interactions. Neither adjacency nor co-production proves an effect, and no direct Indonesia–Malaysia flow is assumed."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, and the EU.",
        "description": "Crude or processed palm oil and related products. Product composition and quantities should be separated by destination and year. [T1:4] [T1:W3]"
      },
      {
        "category": "capital",
        "direction": "Distant importers → Indonesian exporters and associated supply-chain actors.",
        "description": "Trade payments and revenue. Their existence follows the commercial relationship, but the supplied material does not quantify bilateral financial flows or how much reaches farmers and workers."
      },
      {
        "category": "information",
        "direction": "Foreign regulators and buyers → Indonesian suppliers; producer records → buyers and regulators.",
        "description": "Sourcing conditions, certification requirements, plot information, and compliance documentation. EUDR establishes deforestation-free, legality, and geolocation requirements; legal requirements should not be mistaken for evidence that every supplier complies. [T1:W24]"
      },
      {
        "category": "matter",
        "direction": "Indonesian production → distant final consumption, through embodied-resource accounting.",
        "description": "Land-use, water, pollution, and emissions footprints associated with consumed palm oil, including palm oil embedded in manufactured products. Historical input–output research shows why direct imports alone miss some final demand. [T1:W6] No observed flow to the proposed Malaysian spillover system can yet be assigned. Price and sourcing responses remain hypotheses to test."
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Consumers in importing systems**",
        "description": "Contribute to final demand, including demand embedded in manufactured goods."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian exporters, international traders, refiners, and downstream brands**",
        "description": "Coordinate sourcing, investment, processing, and purchasing."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Malaysian producers**",
        "description": "Potential third-party respondents to changing market conditions—not demonstrated respondents in the supplied evidence."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian and importing-market authorities**",
        "description": "Shape trade, bioenergy demand, environmental requirements, and enforcement."
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, certification bodies, researchers, and rights organizations**",
        "description": "Develop standards, assess performance, and scrutinize supply-chain impacts."
      }
    ],
    "causes": {
      "economic": [
        "International food, consumer-goods, and industrial demand creates markets for Indonesian production.",
        "Commodity prices and globally connected markets influence incentives to expand or intensify production. [T1:4] [T1:W5]"
      ],
      "political / institutional": [
        "Foreign renewable-energy policies are identified as external drivers in the Rulli study. Their relevance must be matched to the historical period being analyzed. [T1:1] [T1:4]",
        "Importing-market rules and corporate commitments change sourcing conditions. EUDR establishes obligations, but its effects on Indonesian deforestation or compliance costs are not demonstrated by the legal overview. [T1:W24]"
      ],
      "technological / infrastructural": [
        "Processing and trade infrastructure make distant commodity connections possible. [T1:2]",
        "Traceability systems influence whether buyers can connect products with production sites. Frequently changing sourcing relationships complicate this task. [T1:W18]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Export demand provides revenue, employment, and processing opportunities, while exposing suppliers to external market changes.",
        "**China, Pakistan, and the EU:** Imports supply food and industrial inputs; consumer benefits and compliance costs require destination-specific measurement.",
        "**Malaysia, provisional spillover:** Competing suppliers could gain or lose market opportunities, but neither the direction nor magnitude is established."
      ],
      "ecological / biological": [
        "**Indonesia:** Distant consumption is connected to habitat conversion and fragmentation through production and supply chains. Consumption-based attribution is not equivalent to proving that an individual shipment caused a clearing event. [T1:1] [T1:W6]",
        "**Indonesia:** Historical RSPO research estimated a 33% reduction in deforestation rates in participating plantations, but no detectable causal reduction in peatland forest loss or active fires. [T1:W16]",
        "**Malaysia, provisional spillover:** Any forest effect would depend on an actual production response; no such effect should presently be counted."
      ],
      "political / institutional": [
        "**EU and Indonesia:** Due-diligence and certification systems create monitoring, documentation, and accountability responsibilities. Their establishment is better supported than their effectiveness. [T1:W23] [T1:W24]"
      ],
      "cultural / social / demographic": [
        "**Indonesia:** Internationally connected supply chains can contain labor and land-rights harms alongside economic benefits. The Amnesty investigation traced documented plantation abuses to international consumer-goods supply chains, but represents investigated operations in 2016 rather than current national conditions. [T1:W14]",
        "**Indonesia:** Certification benefits differ across livelihood contexts rather than reaching all communities uniformly. [T1:W17]"
      ],
      "hydrological": [
        "**Indonesia:** Fertilizer-related pollution and water scarcity can form part of the production footprint attributed to distant consumption. Physical impacts remain location-specific. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia and importing systems:** Consumption accounting connects overseas demand with production-side emissions. Forest conversion, peat processes, and mill methane can undermine intended climate benefits, particularly where biofuel accounting assumes carbon neutrality. [T1:4] [T1:W10] [T1:W11]"
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Demand from India through pericoupling and from China, Pakistan, and the EU through telecoupling can amplify intracoupled cultivation, processing, and investment. The evidence links external demand to Indonesian production and associates commodity prices with expansion and forest loss, but does not establish a uniform impact from every additional export shipment. [T1:1] [T1:2] [T1:W5]",
    "**Spatial tradeoffs:** Importing systems obtain vegetable oils and industrial inputs, while many associated habitat, water, labor, and land-rights costs occur in Indonesian production landscapes. Indonesia also receives economic benefits, so this is not simply “foreign benefits versus domestic costs”: gains and burdens are distributed unevenly within Indonesia as well. [T1:4] [T1:W4] [T1:W8] [T1:W14]",
    "**Displacement:** Protecting a certified supply base does not necessarily reduce clearing across the wider landscape. The supplied review reports spatially heterogeneous positive and negative effects outside certified supply bases in Kalimantan, with an insignificant overall net effect in that application. Under the national boundary used here, those domestic effects are intracoupling consequences of an internationally connected intervention. Redirection of exports following foreign restrictions is also reported in the Rulli summary, but requires stronger destination-specific evidence before being treated as an established causal outcome. [T1:5] [T1:8]"
  ],
  "research_gaps": [
    "**Specify the research boundary and period.**",
    "**Trace production origins, direct buyers, and final consumption separately.**",
    "**Distinguish export effects from domestic-demand effects.**",
    "**Build geographically explicit environmental accounts.**",
    "**Measure distributional outcomes and intervention effectiveness.**",
    "**Validate spillovers and develop flow-based governance.**"
  ],
  "evidence_coverage_note": "**Strongest evidence:** Independent studies support producer-side economic benefits, land-cover change, and biodiversity tradeoffs, although at different scales and periods. Historical district evidence comes from [T1:W4], national forest mapping from [T1:W5], and Jambi ecological research from [T1:W8]. The multiple Rulli passages are sections or summaries of one paper, not independent corroborating studies.\n\n**Trade-system coverage:** India, China, Pakistan, and the EU are supported as relevant markets by [T1:4] and [T1:W3], with additional China-specific context in [T1:2]. India’s pericoupling classification follows the supplied maritime-adjacency convention. Regional descriptions in [T1:7] are insufficient to establish additional bilateral trade or investment flows.\n\n**Important limits:** Water results in [T1:W9] are modeled for one watershed; methane observations in [T1:W10] are not a sector-wide inventory. Certification findings concern particular interventions and periods, while [T1:W23] and [T1:W24] establish legal requirements rather than outcomes. The quantities in [T1:W2] are forecasts and should not be used as completed annual observations.\n\n**Inferred without direct measurement:** Bilateral payment distributions, ecological changes within importing countries, and Malaysia’s proposed competitive spillover response remain analytical hypotheses. The supplied excerpts and web summaries support a defensible scoping map, but not a shipment-level causal attribution or a single net sustainability verdict for all Indonesian palm oil.",
  "raw_text": "## 1. Coupling Classification\n\n**Working scope:** Indonesia is the focal coupled human and natural system (CHANS). Because no study period or province is specified, this is a national-scale scoping analysis—not a causal estimate for a particular plantation or export shipment.\n\nFollowing Liu (2017), all three coupling types are relevant:\n\n- **Intracoupling:** Plantation establishment, harvesting, milling, domestic consumption, employment, and interactions with forests, peatlands, and watersheds occur within Indonesia. At this national boundary, movements between Indonesian provinces remain intracoupling.\n- **Pericoupling:** Indonesian palm oil exports to **India** connect adjacent national systems under the supplied maritime-adjacency convention. Actual trade is documented; adjacency alone would not establish a coupling. [T1:W3]\n- **Telecoupling:** Palm oil exports connect Indonesia with distant markets, particularly **China, Pakistan, and the European Union**. International sourcing requirements, payments, and policy signals connect these systems in the opposite direction. [T1:4] [T1:W3]\n\n**Classification clarification:** The supplied Rulli summary groups India with telecoupled importers. Here, India is classified as pericoupled because of country-level maritime adjacency; this is an operational boundary choice rather than a disagreement about whether trade occurs. [T1:4]\n\n**Trade** is the principal telecoupling category. Cross-border investment or technology transfer should be added only when specific transactions are identified.\n\nImportantly, **exports are not the sole source of production pressure**. The supplied Trase assessment estimates that domestic consumption represented 53% of Indonesian production in 2024 and accounted for 67% of attributed deforestation exposure. These are supply-chain exposure estimates, not proof that domestic demand caused that percentage of clearing. [T1:W3]\n\n---\n\n## 2. Intracoupling Analysis — Within Indonesia\n\n### 2.1 Systems Identification\n\n**Focal System**: Indonesia’s palm oil production, processing, and domestic-consumption system\n\n- **Human subsystem:** Independent and contract smallholders, plantation workers, plantation companies, traders, mills, refineries, domestic food and biodiesel industries, government agencies, customary communities, and certification institutions.\n- **Natural subsystem:** Oil palm plantations, tropical forests, peatlands, soils, rivers, groundwater, biodiversity, and atmospheric conditions.\n- **Geographic scope:** Indonesia nationally, with distinct production landscapes in Sumatra, Kalimantan, and Papua. Evidence from Jambi or the Kais watershed should not be treated as nationally representative. [T1:2] [T1:W8] [T1:W9]\n\n### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesian plantations → mills → refineries → domestic consumers or export ports.\n- **Description:** Fresh fruit bunches, crude palm oil, palm kernel products, and refined products. Historical processing expansion illustrates the importance of domestic industrial connections within the export supply chain. [T1:2]\n\n**Matter Flow**\n- **Direction:** Plantation soils and drainage networks → streams and downstream waters.\n- **Description:** Runoff, sediment, and nutrients associated with land conversion and plantation management. These flows are supported by watershed modeling, although their magnitude varies geographically. [T1:W9]\n\n**Capital Flow**\n- **Direction:** Domestic buyers and Indonesian exporters → mills, plantations, workers, households, and service providers.\n- **Description:** Crop payments, wages, operating expenditure, and reinvestment. Historical evidence identifies agricultural labor earnings and local public spending as important pathways through which expansion affected welfare; a complete financial-flow account is not supplied. [T1:W4]\n\n**Energy Flow**\n- **Direction:** Indonesian palm-based biodiesel producers → domestic fuel users.\n- **Description:** Chemical energy supplied through biodiesel consumption. Domestic blending policies connect plantation production with Indonesia’s energy system; quantities and mandate levels must be matched to the study period. [T1:8]\n\n**Information Flow**\n- **Direction:** Regulators, certification bodies, companies, and extension providers ↔ mills and growers.\n- **Description:** Sustainability requirements, production information, traceability records, and management guidance. These connections are uneven: the supplied smallholder study found limited dissemination of corporate zero-deforestation information to independent farmers. [T1:W19] [T1:W23]\n\n### 2.3 Agents\n\n- [Individuals / households] **Smallholders:** Decide whether to plant, replant, intensify, retain alternative crops, or sell land.\n- [Individuals / households] **Workers and local communities:** Supply labor, negotiate employment, exercise land claims, and experience livelihood and environmental changes.\n- [Firms / traders / corporations] **Plantation companies, intermediaries, mills, and refiners:** Make land, sourcing, processing, employment, and investment decisions.\n- [Governments / policymakers] **National and subnational authorities:** Govern land allocation, environmental compliance, labor protection, certification, and domestic bioenergy demand.\n- [Organizations / NGOs] **Certification bodies, farmer organizations, researchers, and rights organizations:** Provide monitoring, collective representation, research, and accountability.\n\nOil palms and wildlife are important biological components, but they should not automatically be classified as agents. A non-human agent designation requires specifying how an organism actively mediates the coupling being analyzed.\n\n### 2.4 Causes\n\n**Economic**\n- Expected returns from domestic and export markets encourage production and processing investment.\n- Historical evidence associates palm oil prices with industrial plantation expansion and forest loss; this does not establish that prices explain all observed change. [T1:W5]\n\n**Political / Institutional**\n- Land-access arrangements, permitting, enforcement, and certification shape where and how production occurs.\n- Presidential Regulation 16/2025 extends ISPO coverage across plantations, downstream industries, and palm-based bioenergy, with differentiated implementation transitions. These are legal requirements, not demonstrated sustainability improvements. [T1:W23]\n\n**Technological / Infrastructural**\n- Milling and refining capacity enable plantation output to enter domestic and international markets. [T1:2]\n- Agronomic management and replanting influence whether additional output comes from higher yields or expanded area. Modeled land-saving benefits depend on accompanying forest and peatland protection. [T1:W20]\n\n**Hydrological**\n- Peat drainage alters plantation landscapes and increases susceptibility to fire and associated damage. [T1:W12]\n- Water availability and pollution constrain sustainability locally; the supplied Rulli summary identifies seasonal water scarcity and fertilizer-related pollution pressures. [T1:1]\n\n### 2.5 Effects\n\n**Economic**\n- **Indonesia:** Historical district-level research identifies poverty reduction, higher household expenditure, increased agricultural labor returns, and greater local public spending alongside oil palm expansion. Benefits are not necessarily distributed equally. [T1:W4]\n\n**Ecological / Biological**\n- **Indonesia:** Expansion can replace forests and fragment habitat. A national study estimated that approximately 32% of primary forest lost during 2001–2019 eventually became oil palm plantations; this is not a claim that oil palm caused all Indonesian forest loss. [T1:W5]\n- **Indonesia:** Jambi field evidence shows that more profitable plantation monocultures generally support less biodiversity and ecosystem multifunctionality than forests or agroforestry. [T1:W8]\n\n**Cultural / Social / Demographic**\n- **Indonesia:** Employment and infrastructure gains can coexist with insecure work, unequal gender outcomes, land conflict, and loss of customary or subsistence livelihoods.\n- Investigations document these harms in particular plantations and communities; they do not establish national prevalence. Certification-related poverty benefits also vary with villages’ initial livelihood systems. [T1:W13] [T1:W14] [T1:W17]\n\n**Hydrological**\n- **Indonesia:** Plantation conversion can alter runoff and nutrient transport. In the Kais watershed, modeling estimated 21% higher surface runoff and substantial increases in nitrogen and phosphorus under the plantation landscape. These are watershed-model results, not nationwide measurements. [T1:W9]\n\n**Climatic / Atmospheric**\n- **Indonesia:** Land conversion, peat drainage, fire, and mill effluent generate greenhouse gas emissions.\n- Measured plantation carbon budgets challenge assumptions that palm biodiesel is automatically carbon neutral; satellite and airborne work also confirms methane emissions at some mills. [T1:W10] [T1:W11]\n\n**Political / Institutional**\n- **Indonesia:** Expanded certification requirements create new responsibilities for traceability, assessment, and compliance. Whether these changes improve environmental and social outcomes depends on implementation and enforcement. [T1:W23]\n\n---\n\n## 3. Pericoupling Analysis — Adjacent Systems\n\nThe clearest supported country-level example is **Indonesia–India palm oil trade**. Regional descriptions also mention cross-border investment and trade, but do not establish sufficiently specific additional country pairs for this analysis. [T1:7]\n\n### 3.1 Systems Identification\n\n**Sending System (adjacent)**: Indonesia — palm oil\n- **Human subsystem:** Growers, mills, refiners, exporters, and trade authorities.\n- **Natural subsystem:** Plantation landscapes, forests, peatlands, soils, and watersheds supplying production.\n- **Geographic scope:** Indonesia; provincial origins require supply-chain tracing.\n\n**Receiving System (adjacent)**: India — palm oil\n- **Human subsystem:** Importers, processors, manufacturers, consumers, and trade regulators.\n- **Natural subsystem:** Agricultural land, freshwater, and ecosystems connected to India’s vegetable-oil system; domestic ecological responses to imports are not quantified here.\n- **Geographic scope:** India nationally; shipment destinations and final consumption locations require further disaggregation.\n\n**Sending System (adjacent)**: India — trade payments\n- **Human subsystem:** Importers and purchasing firms.\n- **Natural subsystem:** India’s food-system resource base; no specific environmental effect of the payment flow is established.\n- **Geographic scope:** India.\n\n**Receiving System (adjacent)**: Indonesia — trade payments\n- **Human subsystem:** Exporters, processors, suppliers, workers, and investors receiving or distributing revenue.\n- **Natural subsystem:** Production landscapes potentially affected by subsequent investment decisions.\n- **Geographic scope:** Indonesia.\n\n### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India.\n- **Description:** Palm oil and associated products. India is identified as Indonesia’s largest foreign market in the supplied Trase assessment. Exact bilateral volumes should be obtained for the selected study year. [T1:W3]\n\n**Capital Flow**\n- **Direction:** Indian purchasers → Indonesian suppliers.\n- **Description:** Payments for traded products. This is an expected commercial counterpart to documented trade, but payment values, ownership destinations, and producer shares are not supplied.\n\n**Matter Flow**\n- **Direction:** Indonesian production → Indian consumption, through embodied-resource accounting.\n- **Description:** Virtual-water and pollution footprints can be assigned to traded palm oil. Associated production emissions and water pollution generally occur at production sites; they are **not physically shipped to India inside the oil**. [T1:1] [T1:4]\n\n### 3.3 Agents\n\n- [Individuals / households] **Indian consumers and Indonesian growers/workers:** Participate in consumption, production, and livelihood decisions.\n- [Firms / traders / corporations] **Indian importers and Indonesian exporters:** Negotiate prices, quantities, sourcing, and delivery.\n- [Governments / policymakers] **Indian and Indonesian authorities:** Shape market access and production requirements.\n- [Organizations / NGOs] **Certification and farmer organizations:** Potentially support compliance and producer participation; their India-specific involvement requires documentation.\n\n### 3.4 Causes\n\n**Economic**\n- Indian demand and Indonesian supply connect the two vegetable-oil systems. India’s importance as a buyer is directly documented. [T1:W3]\n\n**Political / Institutional**\n- Indonesian production and certification requirements shape the conditions under which suppliers participate in trade. The supplied sources do not establish a specific Indian tariff or biofuel policy effect, so none is assumed. [T1:W23]\n\n**Technological / Infrastructural**\n- Indonesian milling, refining, and export infrastructure enable regional supply. National processing expansion is documented, but India-specific port routes and logistics are not provided. [T1:2]\n\n### 3.5 Effects\n\n**Economic**\n- **Indonesia:** The Indian market supports sales opportunities and export revenue, although bilateral income distribution is unmeasured.\n- **India:** Imports provide vegetable-oil supplies for processors and consumers; effects on affordability require price and consumption data.\n\n**Ecological / Biological**\n- **Indonesia:** Indian consumption can be assigned a share of production-related land and biodiversity pressures through footprint accounting. The supplied evidence does not identify a causal deforestation effect per additional tonne exported to India. [T1:1] [T1:W6]\n- **India:** Imports may alter domestic oil-crop production, but land or biodiversity benefits should not be presumed without evidence about substitution.\n\n**Hydrological**\n- **Indonesia:** Water use and nutrient pollution associated with production can be attributed partly to Indian demand.\n- **India:** A virtual-water import does not by itself demonstrate reduced domestic water stress; that requires a counterfactual assessment. [T1:1]\n\n---\n\n## 4. Telecoupling Analysis — Distant Systems\n\n### 4.1 Systems Identification\n\n**Sending System (distant)**: Indonesia — palm oil\n- **Human subsystem:** Growers, plantation companies, mills, refiners, exporters, and regulators.\n- **Natural subsystem:** Plantations, forests, peatlands, biodiversity, soils, and watersheds.\n- **Geographic scope:** Indonesia, with production origins traced below the national level where possible.\n\n**Receiving System (distant)**: Indonesia — payments and sourcing requirements\n- **Human subsystem:** Exporters, processors, growers, certification bodies, and government agencies.\n- **Natural subsystem:** Production landscapes affected by investment, compliance, or sourcing changes.\n- **Geographic scope:** Indonesia.\n\n**Receiving System (distant)**: China — palm oil\n- **Human subsystem:** Importers, processors, manufacturers, consumers, and regulators.\n- **Natural subsystem:** Agricultural land, water resources, and ecosystems connected to food and industrial production; domestic responses to imports are not quantified.\n- **Geographic scope:** China. Its role as an export destination is supported by both the literature and supplied trade context. [T1:2] [T1:W3]\n\n**Sending System (distant)**: China — payments and purchasing signals\n- **Human subsystem:** Importers and purchasing firms.\n- **Natural subsystem:** China’s food-system resource base; no specific environmental consequence of these outward flows is established.\n- **Geographic scope:** China.\n\n**Receiving System (distant)**: Pakistan — palm oil\n- **Human subsystem:** Importers, processors, manufacturers, consumers, and regulators.\n- **Natural subsystem:** Agricultural land, freshwater, and ecosystems connected to vegetable-oil consumption and production.\n- **Geographic scope:** Pakistan, identified as a major Indonesian export market. [T1:W3]\n\n**Sending System (distant)**: Pakistan — trade payments\n- **Human subsystem:** Importers and purchasing firms.\n- **Natural subsystem:** Pakistan’s food-system resource base; effects of payment flows are unmeasured.\n- **Geographic scope:** Pakistan.\n\n**Receiving System (distant)**: European Union — palm oil\n- **Human subsystem:** Importers, food and industrial manufacturers, biofuel actors, consumers, and regulatory authorities.\n- **Natural subsystem:** Member States’ croplands, watersheds, forests, and biodiversity potentially affected by changes in vegetable-oil sourcing.\n- **Geographic scope:** EU market, aggregated here but ideally separated by Member State and product use. [T1:4] [T1:W3]\n\n**Sending System (distant)**: European Union — payments and regulatory information\n- **Human subsystem:** Buyers, European institutions, competent authorities, and certification or auditing organizations.\n- **Natural subsystem:** EU ecosystems targeted by wider climate and biodiversity objectives; actual benefits require evaluation.\n- **Geographic scope:** EU institutions and Member States. [T1:W24]\n\n**Spillover System — provisional**: Malaysia’s palm oil production landscapes\n- **Human subsystem:** Malaysian growers, plantation workers, processors, and regulators potentially affected by changes in competing Indonesian supply, prices, or buyers’ sourcing.\n- **Natural subsystem:** Existing plantations and remaining forests and peatlands potentially affected if Malaysian production adjusts.\n- **Geographic scope:** Malaysia, including production landscapes in Peninsular Malaysia, Sabah, and Sarawak; no location-specific response is established by the supplied evidence.\n\nMalaysia is a **candidate**, not a demonstrated spillover system. Its proposed role concerns third-party responses to Indonesia–distant-market interactions. Neither adjacency nor co-production proves an effect, and no direct Indonesia–Malaysia flow is assumed.\n\n### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, and the EU.\n- **Description:** Crude or processed palm oil and related products. Product composition and quantities should be separated by destination and year. [T1:4] [T1:W3]\n\n**Capital Flow**\n- **Direction:** Distant importers → Indonesian exporters and associated supply-chain actors.\n- **Description:** Trade payments and revenue. Their existence follows the commercial relationship, but the supplied material does not quantify bilateral financial flows or how much reaches farmers and workers.\n\n**Information Flow**\n- **Direction:** Foreign regulators and buyers → Indonesian suppliers; producer records → buyers and regulators.\n- **Description:** Sourcing conditions, certification requirements, plot information, and compliance documentation. EUDR establishes deforestation-free, legality, and geolocation requirements; legal requirements should not be mistaken for evidence that every supplier complies. [T1:W24]\n\n**Matter Flow**\n- **Direction:** Indonesian production → distant final consumption, through embodied-resource accounting.\n- **Description:** Land-use, water, pollution, and emissions footprints associated with consumed palm oil, including palm oil embedded in manufactured products. Historical input–output research shows why direct imports alone miss some final demand. [T1:W6]\n\nNo observed flow to the proposed Malaysian spillover system can yet be assigned. Price and sourcing responses remain hypotheses to test.\n\n### 4.3 Agents\n\n- [Individuals / households] **Consumers in importing systems:** Contribute to final demand, including demand embedded in manufactured goods.\n- [Firms / traders / corporations] **Indonesian exporters, international traders, refiners, and downstream brands:** Coordinate sourcing, investment, processing, and purchasing.\n- [Firms / traders / corporations] **Malaysian producers:** Potential third-party respondents to changing market conditions—not demonstrated respondents in the supplied evidence.\n- [Governments / policymakers] **Indonesian and importing-market authorities:** Shape trade, bioenergy demand, environmental requirements, and enforcement.\n- [Organizations / NGOs] **RSPO, certification bodies, researchers, and rights organizations:** Develop standards, assess performance, and scrutinize supply-chain impacts.\n\n### 4.4 Causes\n\n**Economic**\n- International food, consumer-goods, and industrial demand creates markets for Indonesian production.\n- Commodity prices and globally connected markets influence incentives to expand or intensify production. [T1:4] [T1:W5]\n\n**Political / Institutional**\n- Foreign renewable-energy policies are identified as external drivers in the Rulli study. Their relevance must be matched to the historical period being analyzed. [T1:1] [T1:4]\n- Importing-market rules and corporate commitments change sourcing conditions. EUDR establishes obligations, but its effects on Indonesian deforestation or compliance costs are not demonstrated by the legal overview. [T1:W24]\n\n**Technological / Infrastructural**\n- Processing and trade infrastructure make distant commodity connections possible. [T1:2]\n- Traceability systems influence whether buyers can connect products with production sites. Frequently changing sourcing relationships complicate this task. [T1:W18]\n\n### 4.5 Effects\n\n**Economic**\n- **Indonesia:** Export demand provides revenue, employment, and processing opportunities, while exposing suppliers to external market changes.\n- **China, Pakistan, and the EU:** Imports supply food and industrial inputs; consumer benefits and compliance costs require destination-specific measurement.\n- **Malaysia, provisional spillover:** Competing suppliers could gain or lose market opportunities, but neither the direction nor magnitude is established.\n\n**Ecological / Biological**\n- **Indonesia:** Distant consumption is connected to habitat conversion and fragmentation through production and supply chains. Consumption-based attribution is not equivalent to proving that an individual shipment caused a clearing event. [T1:1] [T1:W6]\n- **Indonesia:** Historical RSPO research estimated a 33% reduction in deforestation rates in participating plantations, but no detectable causal reduction in peatland forest loss or active fires. [T1:W16]\n- **Malaysia, provisional spillover:** Any forest effect would depend on an actual production response; no such effect should presently be counted.\n\n**Political / Institutional**\n- **EU and Indonesia:** Due-diligence and certification systems create monitoring, documentation, and accountability responsibilities. Their establishment is better supported than their effectiveness. [T1:W23] [T1:W24]\n\n**Cultural / Social / Demographic**\n- **Indonesia:** Internationally connected supply chains can contain labor and land-rights harms alongside economic benefits. The Amnesty investigation traced documented plantation abuses to international consumer-goods supply chains, but represents investigated operations in 2016 rather than current national conditions. [T1:W14]\n- **Indonesia:** Certification benefits differ across livelihood contexts rather than reaching all communities uniformly. [T1:W17]\n\n**Hydrological**\n- **Indonesia:** Fertilizer-related pollution and water scarcity can form part of the production footprint attributed to distant consumption. Physical impacts remain location-specific. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia and importing systems:** Consumption accounting connects overseas demand with production-side emissions. Forest conversion, peat processes, and mill methane can undermine intended climate benefits, particularly where biofuel accounting assumes carbon neutrality. [T1:4] [T1:W10] [T1:W11]\n\n---\n\n## 5. Cross-coupling Interactions\n\n- **Amplification:** Demand from India through pericoupling and from China, Pakistan, and the EU through telecoupling can amplify intracoupled cultivation, processing, and investment. The evidence links external demand to Indonesian production and associates commodity prices with expansion and forest loss, but does not establish a uniform impact from every additional export shipment. [T1:1] [T1:2] [T1:W5]\n\n- **Spatial tradeoffs:** Importing systems obtain vegetable oils and industrial inputs, while many associated habitat, water, labor, and land-rights costs occur in Indonesian production landscapes. Indonesia also receives economic benefits, so this is not simply “foreign benefits versus domestic costs”: gains and burdens are distributed unevenly within Indonesia as well. [T1:4] [T1:W4] [T1:W8] [T1:W14]\n\n- **Displacement:** Protecting a certified supply base does not necessarily reduce clearing across the wider landscape. The supplied review reports spatially heterogeneous positive and negative effects outside certified supply bases in Kalimantan, with an insignificant overall net effect in that application. Under the national boundary used here, those domestic effects are intracoupling consequences of an internationally connected intervention. Redirection of exports following foreign restrictions is also reported in the Rulli summary, but requires stronger destination-specific evidence before being treated as an established causal outcome. [T1:5] [T1:8]\n\n---\n\n## 6. Research Gaps and Suggestions\n\n1. **Specify the research boundary and period.**\n Which years, provinces, producer types, and sustainability outcomes are priorities? A national export study, a Jambi smallholder study, and a Papua watershed study require different boundaries and cannot share effect estimates without justification.\n\n2. **Trace production origins, direct buyers, and final consumption separately.**\n Link plantation and mill sourcing with customs records, product codes, ownership, and final-demand accounts. Export ports are not necessarily production origins, and direct import destinations are not necessarily final consumers. Official statistics and input–output accounting provide complementary starting points. [T1:W1] [T1:W6]\n\n3. **Distinguish export effects from domestic-demand effects.**\n Estimate how domestic food use, biodiesel policies, foreign demand, prices, weather, and enforcement separately influence expansion, yields, and environmental outcomes. Use counterfactual methods rather than allocating all plantation impacts to exports.\n\n4. **Build geographically explicit environmental accounts.**\n Combine forest and peat histories with field measurements of methane, water quality, biodiversity, and soil change. Validate watershed models locally and distinguish first-rotation conversion emissions from subsequent rotations. Satellite detections alone do not provide a complete mill-emissions inventory. [T1:W9] [T1:W10] [T1:W11]\n\n5. **Measure distributional outcomes and intervention effectiveness.**\n Disaggregate results by independent versus contracted smallholders, gender, employment status, land tenure, and initial livelihood system. Evaluate actual information access, wages, rights, and environmental additionality—not certification status alone. Different studies find context-dependent welfare benefits and, for some corporate commitments and periods, no additional forest protection. [T1:W17] [T1:W18] [T1:W19]\n\n6. **Validate spillovers and develop flow-based governance.**\n Test Malaysian price, sourcing, and land-use responses before counting spillover effects. For governance, examine arrangements through which buyers, traders, regulators, and producers share traceability costs, support independent smallholders, protect workers and land rights, and monitor outcomes across connected places rather than governing plantations in isolation.\n\n---\n\n## 7. Evidence Coverage\n\n**Strongest evidence:** Independent studies support producer-side economic benefits, land-cover change, and biodiversity tradeoffs, although at different scales and periods. Historical district evidence comes from [T1:W4], national forest mapping from [T1:W5], and Jambi ecological research from [T1:W8]. The multiple Rulli passages are sections or summaries of one paper, not independent corroborating studies.\n\n**Trade-system coverage:** India, China, Pakistan, and the EU are supported as relevant markets by [T1:4] and [T1:W3], with additional China-specific context in [T1:2]. India’s pericoupling classification follows the supplied maritime-adjacency convention. Regional descriptions in [T1:7] are insufficient to establish additional bilateral trade or investment flows.\n\n**Important limits:** Water results in [T1:W9] are modeled for one watershed; methane observations in [T1:W10] are not a sector-wide inventory. Certification findings concern particular interventions and periods, while [T1:W23] and [T1:W24] establish legal requirements rather than outcomes. The quantities in [T1:W2] are forecasts and should not be used as completed annual observations.\n\n**Inferred without direct measurement:** Bilateral payment distributions, ecological changes within importing countries, and Malaysia’s proposed competitive spillover response remain analytical hypotheses. The supplied excerpts and web summaries support a defensible scoping map, but not a shipment-level causal attribution or a single net sustainability verdict for all Indonesian palm oil.",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
    "core_subnational_regions": "Jambi",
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
        "target": "IND",
        "direction": "Bidirectional (Indonesia ↔ India)",
        "bidirectional": true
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
      }
    ]
  }
}
```
