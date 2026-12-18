# 06 — Parsed analysis (re-parsed)

Re-parsed from the saved raw_text by reparse.py (no model calls).

```json
{
  "coupling_classification": "Following Liu’s metacoupling framework (2017), **all three coupling types are relevant**:\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, employment, taxation, and environmental change occur within Indonesia. Domestic demand is substantial: Trase reports domestic consumption of 24.6 million tonnes in 2024, equivalent to 53% of production under its accounting scope. [T1:W1]\n- **Pericoupling:** Indonesia exports palm products to **India and Malaysia**, providing evidence of actual interactions with adjacent countries. Under the supplied country-level adjacency convention, adjacency includes shared maritime boundaries, so **India is pericoupled here**, despite being grouped with distant destinations in one retrieved summary. [T1:W1] [T1:W3] [T1:4]\n- **Telecoupling:** Documented exports connect Indonesia with **China, Pakistan, Bangladesh, the European Union, and the United States**. Foreign consumption, biofuel policies, and sustainability requirements connect these markets to Indonesian production landscapes. [T1:W1] [T1:W3] [T1:4]\n\nThe principal telecoupling category is **trade**. **Knowledge transfer** is also relevant where international certification or sustainability initiatives transmit information and expertise. Cross-border investment and land transfers warrant investigation, but the supplied passages do not establish sufficiently specific investment routes to map them as confirmed flows. [T1:3] [T1:7]",
  "intracoupling": {
    "systems": [
      {
        "role": "focal",
        "name": "Indonesia’s palm oil production–processing–consumption system",
        "human_subsystem": "Independent and company-linked smallholders; plantation workers; Indigenous and other forest-dependent communities; plantation companies, mills, refiners, and biodiesel producers; national and subnational governments; unions and civil-society organizations.",
        "natural_subsystem": "Tropical forests, peatlands, mineral soils, plantation ecosystems, rivers and groundwater, and associated biodiversity.",
        "geographic_scope": "Indonesia nationally, with important production landscapes in Sumatra and Kalimantan and expansion-related governance concerns in Tanah Papua. [T1:2] [T1:W20]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Plantations → Indonesian mills and refineries → domestic users or Indonesian export ports.",
        "description": "Fresh fruit bunches, crude palm oil, and processed palm products. Domestic uses include food and biodiesel; movement to an Indonesian port remains intracoupling until the product crosses the national boundary. [T1:W1] [T1:W3]"
      },
      {
        "category": "matter",
        "direction": "Local water sources → plantations; plantation fields and processing facilities → surrounding soils and receiving waters.",
        "description": "Water use, fertilizer application, nutrient runoff, sediment, and processing effluent connect production with local ecosystems. Available water-impact estimates are location- and method-specific, not national flow totals. [T1:1] [T1:W7] [T1:W9]"
      },
      {
        "category": "capital",
        "direction": "Indonesian buyers and firms → growers and workers; exporters → levy mechanisms → domestic biodiesel and smallholder-support programmes.",
        "description": "Product payments, wages, taxes, levies, subsidies, and reinvestment. Export-levy revenues support biodiesel, replanting, research, infrastructure, and other sector programmes. This domestic redistribution is distinct from the cross-border payment that initially generates export revenue. [T1:W21]"
      },
      {
        "category": "information",
        "direction": "Indonesian regulators, researchers, producer organizations, mills, and unions ↔ growers and workers.",
        "description": "Agronomic advice, certification information, traceability requests, environmental monitoring, and labour-rights training. Information transmission is uneven: surveyed independent smallholders had particularly weak awareness of corporate zero-deforestation commitments. [T1:W13] [T1:W18]"
      },
      {
        "category": "energy",
        "direction": "Indonesian biodiesel producers → domestic fuel users.",
        "description": "Energy supplied through palm-based biodiesel. GAPKI reports increased biodiesel consumption following the shift from B35 to B40 in 2025. Fuel energy and the physical biodiesel carrying it are different analytical attributes, not additive material quantities. [T1:W3]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Smallholders**",
        "description": "Decide whether to adopt, expand, maintain, or replant oil palm, subject to income needs, tenure security, finance, and planting-material access. [T1:W15]"
      },
      {
        "level": "individuals / households",
        "name": "**Workers and forest-dependent communities**",
        "description": "Supply labour, negotiate employment conditions, assert customary rights, and respond to changes in access to forests and livelihoods. [T1:W18] [T1:W19]"
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Plantation companies, mills, refiners, and biodiesel producers**",
        "description": "Organize production, procurement, processing, investment, and market access."
      },
      {
        "level": "governments / policymakers",
        "name": "**National and subnational authorities**",
        "description": "Allocate and review permits, regulate production, collect levies, and administer biodiesel and replanting support. [T1:W20] [T1:W21]"
      },
      {
        "level": "organizations / NGOs",
        "name": "**Unions, civil-society organizations, and researchers**",
        "description": "Support worker representation, document rights concerns, monitor impacts, and test restoration practices. [T1:W10] [T1:W18] [T1:W19]"
      },
      {
        "level": "non-human agents",
        "name": "**Oil palms**",
        "description": "Age-dependent growth, productivity, and carbon dynamics mediate management and replanting decisions. Their role here is biological mediation—not intentional decision-making. [T1:W7] [T1:W15]"
      }
    ],
    "causes": {
      "economic": [
        "Domestic food and biodiesel demand, export earnings, and expected agricultural returns create incentives to produce, replant, or expand. Palm oil prices are associated with plantation expansion and forest loss, although those associations do not establish that prices explain every land-use change. [T1:W1] [T1:W3] [T1:W4]"
      ],
      "political / institutional": [
        "Concession allocation, tenure arrangements, enforcement, export levies, and biodiesel subsidies shape access to land and the distribution of benefits. Fragmented licensing authority can constrain effective forest governance. [T1:W20] [T1:W21]"
      ],
      "ecological / biological": [
        "Plantation age and yield gaps influence production and replanting choices. Higher attainable yields create opportunities for increased output on existing plantations, but environmental benefits depend on accompanying land-use controls. [T1:W15] [T1:W16]"
      ],
      "technological / infrastructural": [
        "Milling and refining capacity enable commercialization and downstream processing. Effluent-management technology also affects methane emissions. [T1:2] [T1:W7]"
      ],
      "hydrological": [
        "Peat drainage and seasonal water constraints shape production practices and environmental consequences; irrigation conditions should not be assumed uniform across Indonesia. [T1:1] [T1:W8]"
      ]
    },
    "effects": {
      "economic": [
        "A district-level study covering 2002–2015 finds that expansion increased agricultural labour returns, accelerated poverty reduction, and increased local government revenues and public spending. These historical benefits do not imply equal gains for every household or plantation setting. [T1:W5]"
      ],
      "ecological / biological": [
        "Approximately 3.09 million hectares of mapped forest loss during 2001–2019 ultimately became oil palm plantations. This is not equivalent to all Indonesian deforestation or exclusively immediate forest-to-plantation conversion. [T1:W4]",
        "Improvements are possible within existing plantations: a Sumatra tree-island experiment increased biodiversity and ecosystem functioning without a statistically significant landscape-scale yield decline. Plantation enrichment nevertheless does not replace rainforest protection. [T1:W10]"
      ],
      "cultural / social / demographic": [
        "Benefits and harms differ across communities. Investigations of two plantation developments document customary forest loss, displacement, and gendered livelihood burdens; these are case findings, not national prevalence estimates. [T1:W19]",
        "Certification-related welfare outcomes also differ by baseline livelihoods, with less favourable outcomes in previously subsistence-oriented communities than in market-oriented villages. [T1:W14]"
      ],
      "hydrological": [
        "Plantation conversion can change runoff and water quality. In the Kais watershed, a model estimated increased surface runoff and nitrogen and phosphorus loading; these results should not be generalized to all plantations. [T1:W9]"
      ],
      "climatic / atmospheric": [
        "Forest conversion, peat drainage, subsidence, and burning generate emissions. Continuing peat degradation means that lower new deforestation does not automatically eliminate production’s climate burden. [T1:W1]",
        "Biodiesel’s climate performance depends strongly on prior land cover, plantation rotation, and methane management—not merely on its renewable feedstock designation. [T1:W7]"
      ],
      "political / institutional": [
        "Licence reviews can identify noncompliance and support concession withdrawals. However, cancellation alone does not establish Indigenous land restitution, livelihood recovery, or durable forest protection. [T1:W20]"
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
        "name": "Indonesia — payments",
        "human_subsystem": "Growers, workers, exporters, processors, and government agencies involved in neighbour-market trade.",
        "natural_subsystem": "Supplying plantations and their associated forests, peatlands, soils, and waters.",
        "geographic_scope": "Indonesia nationally; destination-specific plantation origins remain unresolved."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "India — palm products"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "India — payments",
        "human_subsystem": "Importers, processors, consumers, and trade authorities.",
        "natural_subsystem": "Agricultural land, soils, water, and ecosystems potentially affected by vegetable-oil sourcing and substitution; actual responses are unmeasured here.",
        "geographic_scope": "India nationally; classified as adjacent through its maritime boundary with Indonesia."
      },
      {
        "role": "receiving",
        "system_scope": "adjacent",
        "name": "Malaysia — palm products"
      },
      {
        "role": "sending",
        "system_scope": "adjacent",
        "name": "Malaysia — payments",
        "human_subsystem": "Importing and palm-producing firms, downstream businesses, workers, and regulators.",
        "natural_subsystem": "Plantation landscapes, tropical forests, peatlands, and freshwater ecosystems.",
        "geographic_scope": "Malaysia nationally, including Peninsular Malaysia, Sabah, and Sarawak. Final use versus onward shipment of Indonesian imports is not established by the supplied evidence."
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → India; Indonesia → Malaysia.",
        "description": "Palm oil and related products. Trase identifies India as the largest export destination in its 2024 data; GAPKI reports that shipments to India declined and shipments to Malaysia increased in 2025. Bilateral tonnages are not provided in the supplied summaries. [T1:W1] [T1:W3]"
      },
      {
        "category": "capital",
        "direction": "Indonesian production → consumption accounts associated with Indian and Malaysian purchases.",
        "description": "Payments for palm products. Gross bilateral payment amounts, financing arrangements, and financial-intermediary routes are unavailable. **Matter Flow — virtual water** Water-use and pollution footprints can be allocated through the commodity trade. This is an accounting connection, not a claim that equivalent volumes of irrigation water or polluted water are physically shipped. Destination-specific estimates require supply-chain matching. [T1:1] The regional overview mentions cross-border investment, but it does not identify sufficiently specific origin–destination links to classify particular concession investments as confirmed pericoupling flows. [T1:7]"
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Supplying growers and workers, and importing-country consumers**",
        "description": "Participate through production, employment, and consumption."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Indonesian exporters and Indian and Malaysian buyers**",
        "description": "Select suppliers, negotiate purchases, and organize commodity movements."
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian, Indian, and Malaysian authorities**",
        "description": "Establish the trade and regulatory conditions under which these transactions occur; only Indonesia’s fiscal mechanisms are described in detail in the supplied evidence. [T1:W21]"
      }
    ],
    "causes": {
      "economic": [
        "Neighbouring-country demand creates markets for Indonesian production. The different 2025 shipment trends for India and Malaysia show that adjacent markets do not necessarily change in parallel. [T1:W3]"
      ],
      "political / institutional": [
        "Indonesia’s export duties and levies influence export incentives and domestic prices, including transactions with adjacent buyers. [T1:W21]"
      ],
      "technological / infrastructural": [
        "Processing capacity and trade logistics enable shipments of crude and processed products. National processing expansion is documented, but route-specific transport and processing arrangements require further evidence. [T1:2]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia:** Sales generate export receipts and support supplying businesses and employment.",
        "**India and Malaysia:** Imports provide commodity inputs, but effects on consumer prices, domestic producers, and downstream margins are not quantified."
      ],
      "ecological / biological": [
        "**Indonesia:** Where additional neighbour-market demand induces plantation expansion, forest and habitat pressures may increase. National evidence establishes production–forest connections, but not the share attributable to these individual markets. [T1:W4]",
        "**India and Malaysia:** Imports should not automatically be interpreted as domestic land conservation; substitution among oils and production locations must be examined. [T1:W6]"
      ],
      "hydrological": [
        "**Indonesia:** Supplying plantations may impose water-use and water-quality burdens. Attribution to India or Malaysia requires linking purchases to particular plantations and catchments. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia:** Clearing and peat degradation can contribute to the production footprint associated with neighbour-market consumption. The magnitude depends on the actual sourcing mix; national emissions cannot simply be assigned to either buyer. [T1:W1]"
      ]
    }
  },
  "telecoupling": {
    "systems": [
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Indonesia — palm products and supply-chain information"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Indonesia — payments and foreign market requirements",
        "human_subsystem": "Producers, workers, traders, exporters, processors, regulators, and affected communities.",
        "natural_subsystem": "Supplying plantation landscapes, forests, peatlands, soils, and waters.",
        "geographic_scope": "Indonesia nationally, with subnational production origins to be traced."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "China — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "China — payments",
        "human_subsystem": "Importers, processors, industrial users, consumers, and policymakers; China is specifically identified as a market for processed Indonesian palm oil. [T1:2]",
        "natural_subsystem": "Domestic agricultural land, soils, freshwater, and ecosystems whose responses to imports are not quantified.",
        "geographic_scope": "China nationally."
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Pakistan — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Pakistan — payments",
        "human_subsystem": "Importers, food processors, consumers, and trade authorities.",
        "natural_subsystem": "Agricultural land, soils, freshwater, and ecosystems potentially affected by vegetable-oil substitution.",
        "geographic_scope": "Pakistan nationally; destination confirmed, environmental responses unresolved. [T1:W1]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "Bangladesh — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "Bangladesh — payments",
        "human_subsystem": "Importers, downstream businesses, consumers, and regulators.",
        "natural_subsystem": "Agricultural land and water systems potentially affected by sourcing choices.",
        "geographic_scope": "Bangladesh nationally; exports are documented, but downstream pathways are not supplied. [T1:W3]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "European Union — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "European Union — payments and regulatory information",
        "human_subsystem": "Food, oleochemical, and biofuel businesses; consumers; EU institutions and national regulators.",
        "natural_subsystem": "Agricultural ecosystems, soils, water, and environments affected by alternative feedstock choices; net consequences require assessment.",
        "geographic_scope": "EU market as a multi-country system. [T1:4] [T1:W22]"
      },
      {
        "role": "receiving",
        "system_scope": "distant",
        "name": "United States — palm products"
      },
      {
        "role": "sending",
        "system_scope": "distant",
        "name": "United States — payments and policy information",
        "human_subsystem": "Importers, food and industrial users, consumers, and policymakers.",
        "natural_subsystem": "Agricultural land, freshwater, and ecosystems potentially affected by substitute-oil production.",
        "geographic_scope": "United States nationally; exports and historical bioenergy-policy connections are documented. [T1:W3] [T1:4]"
      },
      {
        "role": "spillover",
        "system_scope": "candidate, not demonstrated",
        "name": "Malaysia as a competing producer",
        "human_subsystem": "Malaysian plantation companies, smallholders, refiners, workers, and regulators potentially affected by changes in Indonesian export availability or buyer sourcing.",
        "natural_subsystem": "Malaysian plantation landscapes, forests, peatlands, and waters that could experience changed production pressure.",
        "geographic_scope": "Malaysia nationally, including producing landscapes in Sabah and Sarawak.",
        "evidence_status": "Malaysia’s importance as a co-producer is established, but a competitive response caused by changes in Indonesian exports is **not demonstrated** in the supplied evidence. This candidate role is distinct from Malaysia’s documented role as a direct pericoupled importer. [T1:W6]",
        "description": "Certification-related effects elsewhere in Kalimantan are also relevant, but under the national boundary used here they remain **within Indonesia**, rather than constituting separate country-level spillover systems. [T1:5]"
      }
    ],
    "flows": [
      {
        "category": "matter",
        "direction": "Indonesia → China, Pakistan, Bangladesh, EU, and United States.",
        "description": "Crude and processed palm products. GAPKI reports total Indonesian palm-product exports of **32.343 million tonnes in 2025**, but this covers multiple products and **all destinations**, including pericoupled markets—not telecoupling alone. [T1:W3]"
      },
      {
        "category": "capital",
        "direction": "Overseas buyers → Indonesian exporters and supplying businesses.",
        "description": "Trade payments and revenue. Industry-reported export earnings reached **US$35.87 billion in 2025**, again covering all export destinations. This is not net national welfare or a measure of who ultimately retains the income. [T1:W3]"
      },
      {
        "category": "information",
        "direction": "Indonesian production → importing-market consumption accounts.",
        "description": "Orders, sourcing requirements, certification information, geolocation, traceability, and compliance documentation. EUDR establishes information requirements; smallholder research indicates that requirements and knowledge do not necessarily reach independent growers effectively. [T1:W22] [T1:W13] **Matter Flow — virtual water** Trade links consumption to water-use and grey-water footprints in producing regions. Grey water is a pollution-assimilation indicator, not a measured volume of polluted water exported in palm oil. [T1:1]"
      },
      {
        "category": "energy",
        "direction": "Indonesia → foreign users of palm-based biofuel feedstocks.",
        "description": "Energy carried by exported products used as fuels. Not all palm exports enter energy systems, and no destination-specific energy balance is supplied. [T1:4] Emissions and land-use footprints should accompany these flows as **attributed impacts**. They are not additional physical shipments of pollution."
      }
    ],
    "agents": [
      {
        "level": "individuals / households",
        "name": "**Consumers in importing markets**",
        "description": "Contribute demand for food and other palm-based products; preferences and consumption patterns help shape sourcing. [T1:4]"
      },
      {
        "level": "individuals / households",
        "name": "**Indonesian growers, workers, and affected communities**",
        "description": "Supply production and labour, negotiate participation, and experience uneven benefits and costs."
      },
      {
        "level": "firms / traders / corporations",
        "name": "**Exporters, international traders, and downstream manufacturers**",
        "description": "Connect plantations with distant markets and implement purchasing requirements. Specific company-level links require tracing. [T1:4]"
      },
      {
        "level": "governments / policymakers",
        "name": "**Indonesian and importing-market authorities**",
        "description": "Shape export incentives, biofuel demand, market access, and due diligence. [T1:W21] [T1:W22]"
      },
      {
        "level": "organizations / NGOs",
        "name": "**RSPO, monitoring organizations, and civil-society groups**",
        "description": "Develop standards, transmit information, monitor sourcing, and support accountability. Their stated objectives should be distinguished from demonstrated outcomes. [T1:3] [T1:W11] [T1:W12]"
      }
    ],
    "causes": {
      "economic": [
        "International food, industrial, and biofuel demand, commodity prices, and expected export returns connect foreign consumption with Indonesian production decisions. [T1:4] [T1:W4]"
      ],
      "political / institutional": [
        "Foreign renewable-energy policies have influenced biofuel demand, while newer deforestation-related requirements shape conditions of market access. These are different policy mechanisms and should not be treated as interchangeable. [T1:4] [T1:W22]",
        "Indonesia’s export duties and levies connect international sales with domestic prices and programme finance. [T1:W21]"
      ],
      "technological / infrastructural": [
        "Refining capacity, trading networks, and traceability infrastructure enable or constrain distant trade and compliance. National processing expansion is documented, while incomplete supply-chain links remain an analytical limitation. [T1:2] [T1:W12]"
      ]
    },
    "effects": {
      "economic": [
        "**Indonesia, sending products:** Exports generate revenue and can support employment and public spending, although gains differ among firms, workers, growers, and communities. [T1:W3] [T1:W5]",
        "**Receiving markets:** Purchases supply food and industrial inputs; net price, welfare, and substitution effects are not quantified here.",
        "**Malaysia, candidate spillover:** Changes in competing producers’ revenues are plausible but unmeasured; even the direction depends on prices and sourcing responses."
      ],
      "political / institutional": [
        "**Indonesia and EU:** EUDR creates legality, deforestation-free production, geolocation, and documentation obligations. These requirements establish a governance connection, not evidence that Indonesian deforestation has already fallen because of the regulation. [T1:W22]"
      ],
      "ecological / biological": [
        "**Indonesia:** International demand is connected to production landscapes experiencing forest conversion and fragmentation, but allocation among individual importing markets requires matched supply-chain evidence. [T1:1]",
        "**Indonesia:** An earlier RSPO evaluation estimated reduced deforestation within certified plantations but no causal reduction in peatland forest loss or fire. A separate evaluation of corporate zero-deforestation commitments detected no additional deforestation reduction during 2018–2020. These findings concern different interventions and evaluation periods. [T1:W11] [T1:W12]"
      ],
      "cultural / social / demographic": [
        "**Indonesia:** Sustainability requirements may change producer participation and benefits, but awareness, traceability, and differentiated prices were weak in surveyed smallholder systems. Certification’s welfare outcomes also varied with communities’ initial livelihoods. [T1:W13] [T1:W14]",
        "**Receiving markets:** Evidence on consumer responses and distributional effects is insufficient."
      ],
      "hydrological": [
        "**Indonesia:** Export production can link distant consumption with local water use and nitrogen pollution. Consumption-based responsibility extends abroad, while the immediate water burdens remain in producing catchments. [T1:1]"
      ],
      "climatic / atmospheric": [
        "**Indonesia and importing biofuel systems:** Forest conversion and peat degradation can undermine intended climate benefits of palm-based biofuels. Outcomes depend on land-use history, rotation, and processing assumptions; they cannot be inferred from feedstock identity alone. [T1:4] [T1:W7]",
        "**Malaysia, candidate spillover:** Any additional emissions resulting from changed competitive production remain a hypothesis requiring evidence."
      ]
    }
  },
  "cross_coupling_interactions": [
    "**Amplification:** Demand from adjacent and distant markets can increase expected returns to Indonesian production, encouraging domestic investment, processing, and potentially plantation expansion. Domestic demand can reinforce these incentives. Price–expansion associations support this mechanism, but do not establish that every additional export shipment causes new clearing. [T1:W1] [T1:W4]",
    "**Spatial tradeoffs:** Importing markets obtain food and industrial inputs, while producing communities can experience forest-access losses, water burdens, and emissions alongside employment and income gains. Distribution also matters within Indonesia: national export earnings do not demonstrate that displaced or forest-dependent households benefit. [T1:1] [T1:W5] [T1:W19]",
    "**Feedback loops:** Export levies connect pericoupled and telecoupled sales to intracoupled biodiesel and replanting support. Changes in domestic demand and productivity can subsequently alter export availability and levy receipts. The net outcome is conditional: a biodiesel model projects reduced export earnings under higher mandates, whereas industry statistics show that domestic consumption and exports both increased in 2025. [T1:W21] [T1:W17] [T1:W3]",
    "**Displacement:** International certification can affect clearing beyond certified supply bases inside Indonesia. The Kalimantan evidence summarized in the retrieved literature identifies both positive and negative effects outside certified areas, with no statistically significant net total conservation effect in that analysis. Therefore, reduced clearing within certified boundaries should not automatically be interpreted as an equivalent landscape-wide reduction. [T1:5]"
  ],
  "research_gaps": [
    "**Specify the study boundary, period, and products.** Distinguish crude palm oil, palm kernel oil, processed products, and biodiesel; harmonize calendar versus marketing years. The supplied production and trade figures should not be combined without checking their coverage.",
    "**Trace production to domestic and foreign end uses.** Link plantations and smallholders to mills, traders, ports, destinations, and final users. Investigate whether importing hubs redistribute products, and avoid double-counting successive shipments. This is essential for attributing deforestation, water, and emissions footprints. [T1:W1] [T1:W12]",
    "**Separate causal effects from exposure and correlation.** Evaluate prices, public policies, certification, and buyer commitments using explicit counterfactuals. Account for pre-existing differences, plantation age, forest availability, and effects outside treated areas. [T1:W4] [T1:W11] [T1:W12]",
    "**Measure distributional outcomes.** Disaggregate income, employment quality, food security, customary rights, and environmental burdens by producer type, gender, tenure, and initial livelihood system. Combine household surveys with community histories and qualitative research. [T1:6] [T1:W14] [T1:W18] [T1:W19]",
    "**Verify external spillovers rather than inferring them from geography.** Test Malaysia’s competitive response and identify any country-specific atmospheric pollution pathways using transport and exposure evidence. The supplied World Bank fire assessment excludes impacts outside Indonesia and cannot establish their magnitude. [T1:W8]",
    "**Develop flow-based governance scenarios.** Assess domestic biodiesel policy together with export requirements, smallholder finance, tenure security, forest protection, and water management. Test whether incentives actually reach independent growers and whether higher yields reduce conversion rather than increase incentives for expansion. [T1:5] [T1:W13] [T1:W15] [T1:W16]"
  ],
  "evidence_coverage_note": "**Relatively strong support:** The connection between Indonesian palm production and forest change is supported by the retrieved Rulli summary and nationwide satellite analysis. Export destinations are corroborated across Trase and GAPKI, although the exact 2025 totals are industry-reported. [T1:1] [T1:W4] [T1:W1] [T1:W3] Country-level coupling classifications additionally use the supplied adjacency convention.\n\n**Context-dependent support:** Livelihood benefits, rights harms, water impacts, and certification outcomes concern different locations, populations, periods, and methods. District-level estimates, two-community investigations, a single-watershed model, and historical certification evaluations cannot establish a uniform national sustainability outcome. [T1:W5] [T1:W19] [T1:W9] [T1:W11] [T1:W14]\n\n**Inferred without direct source verification:** Bilateral payment directions follow the commercial transactions, but banking routes are untraced. Receiving-country environmental responses and Malaysia’s competitive spillover role are analytical hypotheses, not demonstrated findings. Malaysia’s co-producer status alone does not prove displacement or additional clearing there. [T1:W6]\n\n**Coverage limits:** This assessment uses the supplied passages and web-source summaries, not independently checked full texts. Some excerpts are truncated or high-level syntheses. Forecasts and modelled scenarios—including the USDA outlook, intensification scenarios, and biodiesel simulations—must remain distinct from observed outcomes. [T1:1] [T1:2] [T1:W2] [T1:W16] [T1:W17]",
  "raw_text": "The description is broad, so this is a **provisional national-scale scoping analysis**, not a causal estimate of palm oil’s overall sustainability impact. To tailor it, please specify the study period, producing provinces, palm products covered, and priority outcomes—such as livelihoods, biodiversity, water, or greenhouse-gas emissions.\n\n**Working boundary:** Indonesia is the focal coupled human and natural system (CHANS). Provincial and watershed studies inform the analysis but are not treated as nationally representative. At this boundary, movements between Indonesian provinces are intracoupling.\n\n### 1. Coupling Classification\n\nFollowing Liu’s metacoupling framework (2017), **all three coupling types are relevant**:\n\n- **Intracoupling:** Plantation development, processing, domestic consumption, employment, taxation, and environmental change occur within Indonesia. Domestic demand is substantial: Trase reports domestic consumption of 24.6 million tonnes in 2024, equivalent to 53% of production under its accounting scope. [T1:W1]\n- **Pericoupling:** Indonesia exports palm products to **India and Malaysia**, providing evidence of actual interactions with adjacent countries. Under the supplied country-level adjacency convention, adjacency includes shared maritime boundaries, so **India is pericoupled here**, despite being grouped with distant destinations in one retrieved summary. [T1:W1] [T1:W3] [T1:4]\n- **Telecoupling:** Documented exports connect Indonesia with **China, Pakistan, Bangladesh, the European Union, and the United States**. Foreign consumption, biofuel policies, and sustainability requirements connect these markets to Indonesian production landscapes. [T1:W1] [T1:W3] [T1:4]\n\nThe principal telecoupling category is **trade**. **Knowledge transfer** is also relevant where international certification or sustainability initiatives transmit information and expertise. Cross-border investment and land transfers warrant investigation, but the supplied passages do not establish sufficiently specific investment routes to map them as confirmed flows. [T1:3] [T1:7]\n\n### 2. Intracoupling Analysis (within the focal system)\n\n#### 2.1 Systems Identification\n\n**Focal System: Indonesia’s palm oil production–processing–consumption system**\n\n- **Human subsystem:** Independent and company-linked smallholders; plantation workers; Indigenous and other forest-dependent communities; plantation companies, mills, refiners, and biodiesel producers; national and subnational governments; unions and civil-society organizations.\n- **Natural subsystem:** Tropical forests, peatlands, mineral soils, plantation ecosystems, rivers and groundwater, and associated biodiversity.\n- **Geographic scope:** Indonesia nationally, with important production landscapes in Sumatra and Kalimantan and expansion-related governance concerns in Tanah Papua. [T1:2] [T1:W20]\n\n#### 2.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Plantations → Indonesian mills and refineries → domestic users or Indonesian export ports.\n- **Description:** Fresh fruit bunches, crude palm oil, and processed palm products. Domestic uses include food and biodiesel; movement to an Indonesian port remains intracoupling until the product crosses the national boundary. [T1:W1] [T1:W3]\n\n**Matter Flow**\n- **Direction:** Local water sources → plantations; plantation fields and processing facilities → surrounding soils and receiving waters.\n- **Description:** Water use, fertilizer application, nutrient runoff, sediment, and processing effluent connect production with local ecosystems. Available water-impact estimates are location- and method-specific, not national flow totals. [T1:1] [T1:W7] [T1:W9]\n\n**Capital Flow**\n- **Direction:** Indonesian buyers and firms → growers and workers; exporters → levy mechanisms → domestic biodiesel and smallholder-support programmes.\n- **Description:** Product payments, wages, taxes, levies, subsidies, and reinvestment. Export-levy revenues support biodiesel, replanting, research, infrastructure, and other sector programmes. This domestic redistribution is distinct from the cross-border payment that initially generates export revenue. [T1:W21]\n\n**Information Flow**\n- **Direction:** Indonesian regulators, researchers, producer organizations, mills, and unions ↔ growers and workers.\n- **Description:** Agronomic advice, certification information, traceability requests, environmental monitoring, and labour-rights training. Information transmission is uneven: surveyed independent smallholders had particularly weak awareness of corporate zero-deforestation commitments. [T1:W13] [T1:W18]\n\n**Energy Flow**\n- **Direction:** Indonesian biodiesel producers → domestic fuel users.\n- **Description:** Energy supplied through palm-based biodiesel. GAPKI reports increased biodiesel consumption following the shift from B35 to B40 in 2025. Fuel energy and the physical biodiesel carrying it are different analytical attributes, not additive material quantities. [T1:W3]\n\n#### 2.3 Agents\n\n- [Individuals / households] **Smallholders:** Decide whether to adopt, expand, maintain, or replant oil palm, subject to income needs, tenure security, finance, and planting-material access. [T1:W15]\n- [Individuals / households] **Workers and forest-dependent communities:** Supply labour, negotiate employment conditions, assert customary rights, and respond to changes in access to forests and livelihoods. [T1:W18] [T1:W19]\n- [Firms / traders / corporations] **Plantation companies, mills, refiners, and biodiesel producers:** Organize production, procurement, processing, investment, and market access.\n- [Governments / policymakers] **National and subnational authorities:** Allocate and review permits, regulate production, collect levies, and administer biodiesel and replanting support. [T1:W20] [T1:W21]\n- [Organizations / NGOs] **Unions, civil-society organizations, and researchers:** Support worker representation, document rights concerns, monitor impacts, and test restoration practices. [T1:W10] [T1:W18] [T1:W19]\n- [Non-human agents] **Oil palms:** Age-dependent growth, productivity, and carbon dynamics mediate management and replanting decisions. Their role here is biological mediation—not intentional decision-making. [T1:W7] [T1:W15]\n\n#### 2.4 Causes\n\n**Economic**\n- Domestic food and biodiesel demand, export earnings, and expected agricultural returns create incentives to produce, replant, or expand. Palm oil prices are associated with plantation expansion and forest loss, although those associations do not establish that prices explain every land-use change. [T1:W1] [T1:W3] [T1:W4]\n\n**Political / Institutional**\n- Concession allocation, tenure arrangements, enforcement, export levies, and biodiesel subsidies shape access to land and the distribution of benefits. Fragmented licensing authority can constrain effective forest governance. [T1:W20] [T1:W21]\n\n**Ecological / Biological**\n- Plantation age and yield gaps influence production and replanting choices. Higher attainable yields create opportunities for increased output on existing plantations, but environmental benefits depend on accompanying land-use controls. [T1:W15] [T1:W16]\n\n**Technological / Infrastructural**\n- Milling and refining capacity enable commercialization and downstream processing. Effluent-management technology also affects methane emissions. [T1:2] [T1:W7]\n\n**Hydrological**\n- Peat drainage and seasonal water constraints shape production practices and environmental consequences; irrigation conditions should not be assumed uniform across Indonesia. [T1:1] [T1:W8]\n\n#### 2.5 Effects\n\nAll effects below concern **Indonesia**, with local findings identified explicitly.\n\n**Economic**\n- A district-level study covering 2002–2015 finds that expansion increased agricultural labour returns, accelerated poverty reduction, and increased local government revenues and public spending. These historical benefits do not imply equal gains for every household or plantation setting. [T1:W5]\n\n**Ecological / Biological**\n- Approximately 3.09 million hectares of mapped forest loss during 2001–2019 ultimately became oil palm plantations. This is not equivalent to all Indonesian deforestation or exclusively immediate forest-to-plantation conversion. [T1:W4]\n- Improvements are possible within existing plantations: a Sumatra tree-island experiment increased biodiversity and ecosystem functioning without a statistically significant landscape-scale yield decline. Plantation enrichment nevertheless does not replace rainforest protection. [T1:W10]\n\n**Cultural / Social / Demographic**\n- Benefits and harms differ across communities. Investigations of two plantation developments document customary forest loss, displacement, and gendered livelihood burdens; these are case findings, not national prevalence estimates. [T1:W19]\n- Certification-related welfare outcomes also differ by baseline livelihoods, with less favourable outcomes in previously subsistence-oriented communities than in market-oriented villages. [T1:W14]\n\n**Hydrological**\n- Plantation conversion can change runoff and water quality. In the Kais watershed, a model estimated increased surface runoff and nitrogen and phosphorus loading; these results should not be generalized to all plantations. [T1:W9]\n\n**Climatic / Atmospheric**\n- Forest conversion, peat drainage, subsidence, and burning generate emissions. Continuing peat degradation means that lower new deforestation does not automatically eliminate production’s climate burden. [T1:W1]\n- Biodiesel’s climate performance depends strongly on prior land cover, plantation rotation, and methane management—not merely on its renewable feedstock designation. [T1:W7]\n\n**Political / Institutional**\n- Licence reviews can identify noncompliance and support concession withdrawals. However, cancellation alone does not establish Indigenous land restitution, livelihood recovery, or durable forest protection. [T1:W20]\n\n### 3. Pericoupling Analysis (adjacent systems)\n\n#### 3.1 Systems Identification\n\nRoles below are **flow-specific**: a country receiving palm products sends payment in return. Each dual-role block shares one CHANS profile. Payment directions are inferred from commercial trade, not traced through banking records.\n\n**Sending System (adjacent): Indonesia — palm products**\n**Receiving System (adjacent): Indonesia — payments**\n- **Human subsystem:** Growers, workers, exporters, processors, and government agencies involved in neighbour-market trade.\n- **Natural subsystem:** Supplying plantations and their associated forests, peatlands, soils, and waters.\n- **Geographic scope:** Indonesia nationally; destination-specific plantation origins remain unresolved.\n\n**Receiving System (adjacent): India — palm products**\n**Sending System (adjacent): India — payments**\n- **Human subsystem:** Importers, processors, consumers, and trade authorities.\n- **Natural subsystem:** Agricultural land, soils, water, and ecosystems potentially affected by vegetable-oil sourcing and substitution; actual responses are unmeasured here.\n- **Geographic scope:** India nationally; classified as adjacent through its maritime boundary with Indonesia.\n\n**Receiving System (adjacent): Malaysia — palm products**\n**Sending System (adjacent): Malaysia — payments**\n- **Human subsystem:** Importing and palm-producing firms, downstream businesses, workers, and regulators.\n- **Natural subsystem:** Plantation landscapes, tropical forests, peatlands, and freshwater ecosystems.\n- **Geographic scope:** Malaysia nationally, including Peninsular Malaysia, Sabah, and Sarawak. Final use versus onward shipment of Indonesian imports is not established by the supplied evidence.\n\n#### 3.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → India; Indonesia → Malaysia.\n- **Description:** Palm oil and related products. Trase identifies India as the largest export destination in its 2024 data; GAPKI reports that shipments to India declined and shipments to Malaysia increased in 2025. Bilateral tonnages are not provided in the supplied summaries. [T1:W1] [T1:W3]\n\n**Capital Flow**\n- **Direction:** Indian and Malaysian buyers → Indonesian exporters and suppliers.\n- **Description:** Payments for palm products. Gross bilateral payment amounts, financing arrangements, and financial-intermediary routes are unavailable.\n\n**Matter Flow — virtual water**\n- **Direction:** Indonesian production → consumption accounts associated with Indian and Malaysian purchases.\n- **Description:** Water-use and pollution footprints can be allocated through the commodity trade. This is an accounting connection, not a claim that equivalent volumes of irrigation water or polluted water are physically shipped. Destination-specific estimates require supply-chain matching. [T1:1]\n\nThe regional overview mentions cross-border investment, but it does not identify sufficiently specific origin–destination links to classify particular concession investments as confirmed pericoupling flows. [T1:7]\n\n#### 3.3 Agents\n\n- [Individuals / households] **Supplying growers and workers, and importing-country consumers:** Participate through production, employment, and consumption.\n- [Firms / traders / corporations] **Indonesian exporters and Indian and Malaysian buyers:** Select suppliers, negotiate purchases, and organize commodity movements.\n- [Governments / policymakers] **Indonesian, Indian, and Malaysian authorities:** Establish the trade and regulatory conditions under which these transactions occur; only Indonesia’s fiscal mechanisms are described in detail in the supplied evidence. [T1:W21]\n\n#### 3.4 Causes\n\n**Economic**\n- Neighbouring-country demand creates markets for Indonesian production. The different 2025 shipment trends for India and Malaysia show that adjacent markets do not necessarily change in parallel. [T1:W3]\n\n**Political / Institutional**\n- Indonesia’s export duties and levies influence export incentives and domestic prices, including transactions with adjacent buyers. [T1:W21]\n\n**Technological / Infrastructural**\n- Processing capacity and trade logistics enable shipments of crude and processed products. National processing expansion is documented, but route-specific transport and processing arrangements require further evidence. [T1:2]\n\n#### 3.5 Effects\n\nThe production-side effects below are **potential exposures associated with these trade links**, not quantified causal effects of Indian or Malaysian demand.\n\n**Economic**\n- **Indonesia:** Sales generate export receipts and support supplying businesses and employment.\n- **India and Malaysia:** Imports provide commodity inputs, but effects on consumer prices, domestic producers, and downstream margins are not quantified.\n\n**Ecological / Biological**\n- **Indonesia:** Where additional neighbour-market demand induces plantation expansion, forest and habitat pressures may increase. National evidence establishes production–forest connections, but not the share attributable to these individual markets. [T1:W4]\n- **India and Malaysia:** Imports should not automatically be interpreted as domestic land conservation; substitution among oils and production locations must be examined. [T1:W6]\n\n**Hydrological**\n- **Indonesia:** Supplying plantations may impose water-use and water-quality burdens. Attribution to India or Malaysia requires linking purchases to particular plantations and catchments. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia:** Clearing and peat degradation can contribute to the production footprint associated with neighbour-market consumption. The magnitude depends on the actual sourcing mix; national emissions cannot simply be assigned to either buyer. [T1:W1]\n\n### 4. Telecoupling Analysis (distant systems)\n\n#### 4.1 Systems Identification\n\nThe same flow-specific role convention applies: importers receive products and send payments.\n\n**Sending System (distant): Indonesia — palm products and supply-chain information**\n**Receiving System (distant): Indonesia — payments and foreign market requirements**\n- **Human subsystem:** Producers, workers, traders, exporters, processors, regulators, and affected communities.\n- **Natural subsystem:** Supplying plantation landscapes, forests, peatlands, soils, and waters.\n- **Geographic scope:** Indonesia nationally, with subnational production origins to be traced.\n\n**Receiving System (distant): China — palm products**\n**Sending System (distant): China — payments**\n- **Human subsystem:** Importers, processors, industrial users, consumers, and policymakers; China is specifically identified as a market for processed Indonesian palm oil. [T1:2]\n- **Natural subsystem:** Domestic agricultural land, soils, freshwater, and ecosystems whose responses to imports are not quantified.\n- **Geographic scope:** China nationally.\n\n**Receiving System (distant): Pakistan — palm products**\n**Sending System (distant): Pakistan — payments**\n- **Human subsystem:** Importers, food processors, consumers, and trade authorities.\n- **Natural subsystem:** Agricultural land, soils, freshwater, and ecosystems potentially affected by vegetable-oil substitution.\n- **Geographic scope:** Pakistan nationally; destination confirmed, environmental responses unresolved. [T1:W1]\n\n**Receiving System (distant): Bangladesh — palm products**\n**Sending System (distant): Bangladesh — payments**\n- **Human subsystem:** Importers, downstream businesses, consumers, and regulators.\n- **Natural subsystem:** Agricultural land and water systems potentially affected by sourcing choices.\n- **Geographic scope:** Bangladesh nationally; exports are documented, but downstream pathways are not supplied. [T1:W3]\n\n**Receiving System (distant): European Union — palm products**\n**Sending System (distant): European Union — payments and regulatory information**\n- **Human subsystem:** Food, oleochemical, and biofuel businesses; consumers; EU institutions and national regulators.\n- **Natural subsystem:** Agricultural ecosystems, soils, water, and environments affected by alternative feedstock choices; net consequences require assessment.\n- **Geographic scope:** EU market as a multi-country system. [T1:4] [T1:W22]\n\n**Receiving System (distant): United States — palm products**\n**Sending System (distant): United States — payments and policy information**\n- **Human subsystem:** Importers, food and industrial users, consumers, and policymakers.\n- **Natural subsystem:** Agricultural land, freshwater, and ecosystems potentially affected by substitute-oil production.\n- **Geographic scope:** United States nationally; exports and historical bioenergy-policy connections are documented. [T1:W3] [T1:4]\n\n**Spillover System — candidate, not demonstrated: Malaysia as a competing producer**\n- **Human subsystem:** Malaysian plantation companies, smallholders, refiners, workers, and regulators potentially affected by changes in Indonesian export availability or buyer sourcing.\n- **Natural subsystem:** Malaysian plantation landscapes, forests, peatlands, and waters that could experience changed production pressure.\n- **Geographic scope:** Malaysia nationally, including producing landscapes in Sabah and Sarawak.\n- **Evidence status:** Malaysia’s importance as a co-producer is established, but a competitive response caused by changes in Indonesian exports is **not demonstrated** in the supplied evidence. This candidate role is distinct from Malaysia’s documented role as a direct pericoupled importer. [T1:W6]\n\nCertification-related effects elsewhere in Kalimantan are also relevant, but under the national boundary used here they remain **within Indonesia**, rather than constituting separate country-level spillover systems. [T1:5]\n\n#### 4.2 Flows Analysis\n\n**Matter Flow**\n- **Direction:** Indonesia → China, Pakistan, Bangladesh, EU, and United States.\n- **Description:** Crude and processed palm products. GAPKI reports total Indonesian palm-product exports of **32.343 million tonnes in 2025**, but this covers multiple products and **all destinations**, including pericoupled markets—not telecoupling alone. [T1:W3]\n\n**Capital Flow**\n- **Direction:** Overseas buyers → Indonesian exporters and supplying businesses.\n- **Description:** Trade payments and revenue. Industry-reported export earnings reached **US$35.87 billion in 2025**, again covering all export destinations. This is not net national welfare or a measure of who ultimately retains the income. [T1:W3]\n\n**Information Flow**\n- **Direction:** Foreign buyers, regulators, and certification organizations ↔ Indonesian companies, growers, and authorities.\n- **Description:** Orders, sourcing requirements, certification information, geolocation, traceability, and compliance documentation. EUDR establishes information requirements; smallholder research indicates that requirements and knowledge do not necessarily reach independent growers effectively. [T1:W22] [T1:W13]\n\n**Matter Flow — virtual water**\n- **Direction:** Indonesian production → importing-market consumption accounts.\n- **Description:** Trade links consumption to water-use and grey-water footprints in producing regions. Grey water is a pollution-assimilation indicator, not a measured volume of polluted water exported in palm oil. [T1:1]\n\n**Energy Flow**\n- **Direction:** Indonesia → foreign users of palm-based biofuel feedstocks.\n- **Description:** Energy carried by exported products used as fuels. Not all palm exports enter energy systems, and no destination-specific energy balance is supplied. [T1:4]\n\nEmissions and land-use footprints should accompany these flows as **attributed impacts**. They are not additional physical shipments of pollution.\n\n#### 4.3 Agents\n\n- [Individuals / households] **Consumers in importing markets:** Contribute demand for food and other palm-based products; preferences and consumption patterns help shape sourcing. [T1:4]\n- [Individuals / households] **Indonesian growers, workers, and affected communities:** Supply production and labour, negotiate participation, and experience uneven benefits and costs.\n- [Firms / traders / corporations] **Exporters, international traders, and downstream manufacturers:** Connect plantations with distant markets and implement purchasing requirements. Specific company-level links require tracing. [T1:4]\n- [Governments / policymakers] **Indonesian and importing-market authorities:** Shape export incentives, biofuel demand, market access, and due diligence. [T1:W21] [T1:W22]\n- [Organizations / NGOs] **RSPO, monitoring organizations, and civil-society groups:** Develop standards, transmit information, monitor sourcing, and support accountability. Their stated objectives should be distinguished from demonstrated outcomes. [T1:3] [T1:W11] [T1:W12]\n\n#### 4.4 Causes\n\n**Economic**\n- International food, industrial, and biofuel demand, commodity prices, and expected export returns connect foreign consumption with Indonesian production decisions. [T1:4] [T1:W4]\n\n**Political / Institutional**\n- Foreign renewable-energy policies have influenced biofuel demand, while newer deforestation-related requirements shape conditions of market access. These are different policy mechanisms and should not be treated as interchangeable. [T1:4] [T1:W22]\n- Indonesia’s export duties and levies connect international sales with domestic prices and programme finance. [T1:W21]\n\n**Technological / Infrastructural**\n- Refining capacity, trading networks, and traceability infrastructure enable or constrain distant trade and compliance. National processing expansion is documented, while incomplete supply-chain links remain an analytical limitation. [T1:2] [T1:W12]\n\n#### 4.5 Effects\n\n**Economic**\n- **Indonesia, sending products:** Exports generate revenue and can support employment and public spending, although gains differ among firms, workers, growers, and communities. [T1:W3] [T1:W5]\n- **Receiving markets:** Purchases supply food and industrial inputs; net price, welfare, and substitution effects are not quantified here.\n- **Malaysia, candidate spillover:** Changes in competing producers’ revenues are plausible but unmeasured; even the direction depends on prices and sourcing responses.\n\n**Political / Institutional**\n- **Indonesia and EU:** EUDR creates legality, deforestation-free production, geolocation, and documentation obligations. These requirements establish a governance connection, not evidence that Indonesian deforestation has already fallen because of the regulation. [T1:W22]\n\n**Ecological / Biological**\n- **Indonesia:** International demand is connected to production landscapes experiencing forest conversion and fragmentation, but allocation among individual importing markets requires matched supply-chain evidence. [T1:1]\n- **Indonesia:** An earlier RSPO evaluation estimated reduced deforestation within certified plantations but no causal reduction in peatland forest loss or fire. A separate evaluation of corporate zero-deforestation commitments detected no additional deforestation reduction during 2018–2020. These findings concern different interventions and evaluation periods. [T1:W11] [T1:W12]\n\n**Cultural / Social / Demographic**\n- **Indonesia:** Sustainability requirements may change producer participation and benefits, but awareness, traceability, and differentiated prices were weak in surveyed smallholder systems. Certification’s welfare outcomes also varied with communities’ initial livelihoods. [T1:W13] [T1:W14]\n- **Receiving markets:** Evidence on consumer responses and distributional effects is insufficient.\n\n**Hydrological**\n- **Indonesia:** Export production can link distant consumption with local water use and nitrogen pollution. Consumption-based responsibility extends abroad, while the immediate water burdens remain in producing catchments. [T1:1]\n\n**Climatic / Atmospheric**\n- **Indonesia and importing biofuel systems:** Forest conversion and peat degradation can undermine intended climate benefits of palm-based biofuels. Outcomes depend on land-use history, rotation, and processing assumptions; they cannot be inferred from feedstock identity alone. [T1:4] [T1:W7]\n- **Malaysia, candidate spillover:** Any additional emissions resulting from changed competitive production remain a hypothesis requiring evidence.\n\n### 5. Cross-coupling Interactions\n\n- **Amplification:** Demand from adjacent and distant markets can increase expected returns to Indonesian production, encouraging domestic investment, processing, and potentially plantation expansion. Domestic demand can reinforce these incentives. Price–expansion associations support this mechanism, but do not establish that every additional export shipment causes new clearing. [T1:W1] [T1:W4]\n\n- **Spatial tradeoffs:** Importing markets obtain food and industrial inputs, while producing communities can experience forest-access losses, water burdens, and emissions alongside employment and income gains. Distribution also matters within Indonesia: national export earnings do not demonstrate that displaced or forest-dependent households benefit. [T1:1] [T1:W5] [T1:W19]\n\n- **Feedback loops:** Export levies connect pericoupled and telecoupled sales to intracoupled biodiesel and replanting support. Changes in domestic demand and productivity can subsequently alter export availability and levy receipts. The net outcome is conditional: a biodiesel model projects reduced export earnings under higher mandates, whereas industry statistics show that domestic consumption and exports both increased in 2025. [T1:W21] [T1:W17] [T1:W3]\n\n- **Displacement:** International certification can affect clearing beyond certified supply bases inside Indonesia. The Kalimantan evidence summarized in the retrieved literature identifies both positive and negative effects outside certified areas, with no statistically significant net total conservation effect in that analysis. Therefore, reduced clearing within certified boundaries should not automatically be interpreted as an equivalent landscape-wide reduction. [T1:5]\n\n### 6. Research Gaps and Suggestions\n\n1. **Specify the study boundary, period, and products.** Distinguish crude palm oil, palm kernel oil, processed products, and biodiesel; harmonize calendar versus marketing years. The supplied production and trade figures should not be combined without checking their coverage.\n\n2. **Trace production to domestic and foreign end uses.** Link plantations and smallholders to mills, traders, ports, destinations, and final users. Investigate whether importing hubs redistribute products, and avoid double-counting successive shipments. This is essential for attributing deforestation, water, and emissions footprints. [T1:W1] [T1:W12]\n\n3. **Separate causal effects from exposure and correlation.** Evaluate prices, public policies, certification, and buyer commitments using explicit counterfactuals. Account for pre-existing differences, plantation age, forest availability, and effects outside treated areas. [T1:W4] [T1:W11] [T1:W12]\n\n4. **Measure distributional outcomes.** Disaggregate income, employment quality, food security, customary rights, and environmental burdens by producer type, gender, tenure, and initial livelihood system. Combine household surveys with community histories and qualitative research. [T1:6] [T1:W14] [T1:W18] [T1:W19]\n\n5. **Verify external spillovers rather than inferring them from geography.** Test Malaysia’s competitive response and identify any country-specific atmospheric pollution pathways using transport and exposure evidence. The supplied World Bank fire assessment excludes impacts outside Indonesia and cannot establish their magnitude. [T1:W8]\n\n6. **Develop flow-based governance scenarios.** Assess domestic biodiesel policy together with export requirements, smallholder finance, tenure security, forest protection, and water management. Test whether incentives actually reach independent growers and whether higher yields reduce conversion rather than increase incentives for expansion. [T1:5] [T1:W13] [T1:W15] [T1:W16]\n\n### 7. Evidence Coverage\n\n**Relatively strong support:** The connection between Indonesian palm production and forest change is supported by the retrieved Rulli summary and nationwide satellite analysis. Export destinations are corroborated across Trase and GAPKI, although the exact 2025 totals are industry-reported. [T1:1] [T1:W4] [T1:W1] [T1:W3] Country-level coupling classifications additionally use the supplied adjacency convention.\n\n**Context-dependent support:** Livelihood benefits, rights harms, water impacts, and certification outcomes concern different locations, populations, periods, and methods. District-level estimates, two-community investigations, a single-watershed model, and historical certification evaluations cannot establish a uniform national sustainability outcome. [T1:W5] [T1:W19] [T1:W9] [T1:W11] [T1:W14]\n\n**Inferred without direct source verification:** Bilateral payment directions follow the commercial transactions, but banking routes are untraced. Receiving-country environmental responses and Malaysia’s competitive spillover role are analytical hypotheses, not demonstrated findings. Malaysia’s co-producer status alone does not prove displacement or additional clearing there. [T1:W6]\n\n**Coverage limits:** This assessment uses the supplied passages and web-source summaries, not independently checked full texts. Some excerpts are truncated or high-level syntheses. Forecasts and modelled scenarios—including the USDA outlook, intensification scenarios, and biodiesel simulations—must remain distinct from observed outcomes. [T1:1] [T1:2] [T1:W2] [T1:W16] [T1:W17]",
  "pericoupling_info": null,
  "country_pericoupling_info": {
    "focal_country": "Indonesia (IDN)",
    "mode": "national",
    "pair_results": "Indonesia (IDN) ↔ India (IND) (at sea): PERICOUPLED; Indonesia (IDN) ↔ Malaysia (MYS): PERICOUPLED; Indonesia (IDN) ↔ China (CHN): TELECOUPLED; Indonesia (IDN) ↔ Pakistan (PAK): TELECOUPLED; Indonesia (IDN) ↔ Bangladesh (BGD): TELECOUPLED; Indonesia (IDN) ↔ United States (USA): TELECOUPLED; Indonesia (IDN) ↔ European Union: TELECOUPLED",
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
      "USA"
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
        "target": "CHN",
        "direction": "Indonesia → China",
        "bidirectional": false
      },
      {
        "category": "information",
        "source": "IDN",
        "target": "PAK",
        "direction": "Indonesia → Pakistan",
        "bidirectional": false
      },
      {
        "category": "information",
        "source": "IDN",
        "target": "BGD",
        "direction": "Indonesia → Bangladesh",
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
        "source": "IDN",
        "target": "USA",
        "direction": "Bidirectional (Indonesia ↔ United States)",
        "bidirectional": true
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
      }
    ]
  }
}
```
