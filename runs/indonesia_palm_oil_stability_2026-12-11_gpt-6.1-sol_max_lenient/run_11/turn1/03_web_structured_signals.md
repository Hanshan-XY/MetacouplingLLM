# 03 — Web structured signals

Parsed map signals derived from the web results.

```json
{
  "focal_country": "IDN",
  "receiving_systems": [
    {
      "country": "IND",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2",
        "W3"
      ],
      "reason": "Largest foreign market for Indonesian palm oil in Trase's analysis; also a principal forecast export destination for 2026/27."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2",
        "W3"
      ],
      "reason": "Indonesian palm oil export destination that overtook China in Trase's analysis; also a principal forecast market for 2026/27."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2",
        "W3"
      ],
      "reason": "Explicitly identified as an Indonesian palm oil export market, although surpassed by Pakistan in Trase's analysis."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ],
      "reason": "Explicit destination for Indonesian palm oil shipments, which roughly halved between 2018 and 2024.",
      "supranational_members": [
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
      "country": "USA",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W6"
      ],
      "reason": "Historical modeled final-demand center for Indonesian palm and palm-kernel oil, including indirect consumption through goods and services."
    },
    {
      "country": "JPN",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W6"
      ],
      "reason": "Historical modeled final-demand center for Indonesian palm and palm-kernel oil, including indirect consumption through goods and services."
    }
  ],
  "spillover_systems": [
    {
      "country": "MYS",
      "kind": "proxy",
      "confidence": 0.78,
      "evidence": [
        "W7"
      ],
      "reason": "Major palm-oil co-producer alongside Indonesia, with 85% combined historical global supply; competing-producer context, not a demonstrated recipient of Indonesian spillovers."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Indonesian palm oil exports to India, identified as the largest foreign market in the 2024-based analysis and a principal forecast destination for 2026/27.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2",
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "PAK",
      "direction": "Indonesia → Pakistan",
      "description": "Indonesian palm oil exports to Pakistan, which overtook China in the 2024-based analysis and remains a principal forecast destination for 2026/27.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2",
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHN",
      "direction": "Indonesia → China",
      "description": "Indonesian palm oil exports to China, identified as a foreign market in the 2024-based analysis and a principal forecast destination for 2026/27.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2",
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "European Union",
      "direction": "Indonesia → European Union",
      "description": "Indonesian palm oil shipments to the European Union roughly halved between 2018 and 2024.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ],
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
      "source_country": "IDN",
      "target_country": "USA",
      "direction": "Indonesia → United States",
      "description": "Modeled Indonesian palm and palm-kernel oil supply-chain contribution to United States final demand during 2000–2013, including embodied consumption; not a verified direct-shipment route.",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W6"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "JPN",
      "direction": "Indonesia → Japan",
      "description": "Modeled Indonesian palm and palm-kernel oil supply-chain contribution to Japanese final demand during 2000–2013, including embodied consumption; not a verified direct-shipment route.",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W6"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "Official 2025 estate-crop statistics include provincial oil-palm area and production.",
        "Trade tables distinguish HS codes, export destinations, and import origins.",
        "Production totals combine establishment-survey data with government smallholder statistics."
      ],
      "relevance_score": 0.83,
      "source_type": "government"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "Indonesian palm oil production is forecast at 45.2 million tonnes in 2026/27.",
        "Domestic use is forecast at 25.3 million tonnes assuming continued B50 implementation.",
        "Palm oil exports are forecast at 20 million tonnes.",
        "India, Pakistan, and China are principal forecast export destinations."
      ],
      "relevance_score": 0.94,
      "source_type": "government"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "India remained the largest foreign market, while Pakistan overtook China.",
        "EU shipments roughly halved between 2018 and 2024.",
        "About 32,000 hectares of forest were converted for palm oil in 2024.",
        "Assessed land-conversion and peat emissions averaged 215 million tonnes CO2e annually during 2015–2024."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "During 2002–2015, a ten-percentage-point increase in district oil-palm land share corresponded to approximately six percentage points faster poverty reduction.",
        "Higher agricultural labor returns principally explained household expenditure gains.",
        "Expansion also increased deforestation, fires, certain health problems, and conflict."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Mapped Indonesian oil-palm area reached 16.24 million hectares by 2019.",
        "Approximately 3.09 million hectares of primary forest lost during 2001–2019 eventually became oil-palm plantations.",
        "A 1% fall in palm oil prices was associated with 0.68% less forest loss."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "The modeled Indonesian palm oil footprint rose from 7.7 to 30.0 million tonnes annually during 2000–2013.",
        "India, China, the United States, and Japan were important final-demand centers.",
        "Consumption outside Indonesia accounted for approximately 86–88% of the calculated 2000–2010 land-use-change footprint.",
        "Consumption accounting includes demand embodied in manufactured goods and services."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "Indonesia and Malaysia supplied 85% of global palm oil in the historical statistics summarized.",
        "Palm oil production affects at least 193 threatened species.",
        "Oil palm produced 35% of vegetable oil on less than 10% of land allocated to oil crops.",
        "Indiscriminate substitution could displace biodiversity pressures to other oil crops."
      ],
      "relevance_score": 0.88,
      "source_type": "international_organization"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "Jambi plantation monocultures generally increased profitability while reducing biodiversity.",
        "Retaining rainforest was crucial for landscape biodiversity.",
        "Under high-profit expectations, decomposition and organic carbon storage remained below half their potential."
      ],
      "relevance_score": 0.92,
      "source_type": "academic"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "SWAT+ modeling assessed plantation expansion in Indonesia's Kais River watershed.",
        "Modeled surface runoff increased 21% and sediment yields increased 16.9%.",
        "Modeled total nitrogen increased 78% and total phosphorus increased 144%."
      ],
      "relevance_score": 0.93,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "GHGSat detected three methane plumes at Indonesian palm oil mills.",
        "One Indonesian plume had an estimated emission rate of 515 ± 303 kilograms of methane per hour.",
        "Available satellite observations could not independently constrain sector-wide emissions."
      ],
      "relevance_score": 0.91,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "Measured plantation fluxes produced higher biodiesel emissions estimates than assessments assuming carbon neutrality.",
        "Measured peat-soil respiration was 2.6 times greater than on mineral soils.",
        "Second-rotation plantations or plantations on degraded land could deliver pronounced greenhouse gas savings."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "Approximately 2.6 million hectares burned in Indonesia during June–October 2015.",
        "Estimated domestic damages and losses reached US$16.1 billion, equivalent to 1.9% of GDP.",
        "Peat drainage and conversion, driven substantially by palm oil development, heightened fire risk.",
        "Not all fires were set for oil palm, and regional or global costs were excluded."
      ],
      "relevance_score": 0.88,
      "source_type": "international_organization"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "The 2021 three-village investigation reported plantation expansion without genuine consultation or adequate compensation.",
        "Residents associated plantation drainage with salinity, poorer crop yields, and freshwater difficulties.",
        "Reported harassment, intimidation, and prosecutions discouraged opposition to plantation expansion."
      ],
      "relevance_score": 0.95,
      "source_type": "ngo"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "The 2016 investigation interviewed 120 workers at Wilmar-linked Indonesian plantations.",
        "Reported abuses included hazardous child labor, low wages, and dangerous chemical exposure.",
        "Supply-chain research traced plantation oil to nine international consumer-goods companies."
      ],
      "relevance_score": 0.94,
      "source_type": "ngo"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "The 2024 dialogue covered women workers in Indonesia's palm oil and fisheries sectors.",
        "Participants identified casual employment, discrimination, and sexual harassment risks.",
        "Chemical exposure during fertilization was highlighted as an occupational-health concern."
      ],
      "relevance_score": 0.84,
      "source_type": "international_organization"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "RSPO certification reduced estimated deforestation rates by 33% in participating plantations during the 2001–2015 study period.",
        "No causal reduction in peatland forest loss or active fire rates was detected.",
        "Certified areas contained less than 1% of forest remaining within Indonesian oil-palm plantations by 2015."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "The study analyzed poverty information for 36,311 Indonesian villages during 2000–2018.",
        "Certification was associated with reduced poverty in villages initially dependent on market-based livelihoods.",
        "Comparable poverty benefits were not observed in initially subsistence-based villages."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "Commitment-linked concessions had annual deforestation rates below 1% during 2018–2020.",
        "Comparable declines outside commitments meant no additional forest protection was detected.",
        "Estimated one-year persistence of mill-to-refinery sourcing relationships was 47%."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "The study surveyed 1,541 farm households in 73 Sumatran villages.",
        "Independent smallholders generally lacked information and support concerning zero-deforestation commitments.",
        "No price premium was found for selling to committed mills.",
        "Average village deforestation did not differ significantly between committed and other sourcing areas."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Estimated yields reached 62% of attainable yield on large plantations and 53% on smallholder plantations.",
        "Modeled intensification with restricted expansion could spare 2.6 million hectares and avoid 732 million tonnes CO2e during 2018–2035.",
        "Projected benefits depended on explicit protection of forests and peatlands."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "A five-year Sumatran experiment established 52 tree islands within an industrial plantation.",
        "Tree islands generally increased biodiversity and ecosystem functioning.",
        "Enrichment did not reduce overall landscape-scale oil-palm yield.",
        "Tree enrichment cannot replace protection of remaining forests."
      ],
      "relevance_score": 0.92,
      "source_type": "academic"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "The 2021-production LCA covered Indonesia, Malaysia, Thailand, Colombia, and Nigeria.",
        "From a market perspective, certified oil had 36% lower modeled global warming potential and 37% lower nature-occupation impacts.",
        "Peat cultivation and effluent biogas capture explained major impact differences.",
        "Pooled comparisons do not establish Indonesia-specific causal certification effects."
      ],
      "relevance_score": 0.91,
      "source_type": "academic"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Presidential Regulation 16/2025 became effective on March 19, 2025, replacing Regulation 44/2020.",
        "ISPO coverage extends to plantations, downstream palm oil industries, and palm-based bioenergy.",
        "Certification transitions are four years for smallholders and two years for downstream and bioenergy businesses.",
        "The regulation establishes requirements rather than demonstrated sustainability outcomes."
      ],
      "relevance_score": 0.96,
      "source_type": "government"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "EUDR covers oil palm and specified derived products.",
        "Requirements include legal, deforestation-free production and plot geolocation information.",
        "The deforestation cutoff is December 31, 2020.",
        "The overview lists application from December 30, 2026 for large and medium companies and June 30, 2027 for most micro and small enterprises."
      ],
      "relevance_score": 0.93,
      "source_type": "government"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "Indonesia initiated DS593 challenging EU palm oil and palm-based biofuel measures.",
        "Indonesia did not establish that key EU biofuel limits were more trade-restrictive than necessary.",
        "The panel identified discriminatory administration linked to outdated reviews and low-risk criteria.",
        "Suspension-of-concessions arbitration was suspended from June 29, 2026."
      ],
      "relevance_score": 0.94,
      "source_type": "international_organization"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia palm oil 2025 export volumes by destination",
    "Indonesia palm oil EUDR smallholder compliance costs",
    "Indonesia palm oil export payment values by destination",
    "Indonesia palm oil peat fires transboundary haze affected countries",
    "Indonesia palm oil plantation labor conditions recent worker surveys"
  ]
}
```
