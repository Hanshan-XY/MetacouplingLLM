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
        "W1",
        "W2"
      ],
      "reason": "Largest Indonesian palm oil destination in Trase's analysis and a principal destination in USDA's outlook."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2"
      ],
      "reason": "Second-largest Indonesian palm oil destination behind India in Trase's analysis; also named a principal destination by USDA."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.96,
      "evidence": [
        "W1"
      ],
      "reason": "Named a principal Indonesian palm oil export destination in USDA's 2026/27 outlook."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2"
      ],
      "reason": "Received 1.9 million tonnes of Indonesian palm oil in 2024.",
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
    }
  ],
  "spillover_systems": [
    {
      "country": "MYS",
      "kind": "proxy",
      "confidence": 0.82,
      "evidence": [
        "W7"
      ],
      "reason": "Major co-producer used as a competition-context proxy: IUCN's 2018 brief reports that Indonesia and Malaysia jointly supplied about 85% of global palm oil. No specific bilateral spillover is established."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Indonesian palm oil exports to India, identified as the largest destination in Trase's analysis.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "PAK",
      "direction": "Indonesia → Pakistan",
      "description": "Indonesian palm oil exports to Pakistan, identified by Trase as the second-largest destination behind India.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHN",
      "direction": "Indonesia → China",
      "description": "Indonesian palm oil exports to China, listed among principal destinations in USDA's 2026/27 outlook; no bilateral volume is specified.",
      "kind": "direct",
      "confidence": 0.96,
      "evidence": [
        "W1"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "European Union",
      "direction": "Indonesia → European Union",
      "description": "Indonesian palm oil exports to the European Union declined from 3.78 million tonnes in 2018 to 1.9 million tonnes in 2024.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2"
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
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "El Niño drought underlies Jakarta's reduced 2026/27 production forecast of 45.2 million tonnes.",
        "Domestic consumption is forecast at 25.3 million tonnes assuming continued B50 implementation.",
        "Palm oil exports are forecast to fall 20% to 20 million tonnes in 2026/27.",
        "India, Pakistan and China are principal Indonesian palm oil export destinations."
      ],
      "relevance_score": 0.96,
      "source_type": "government"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "EU-bound Indonesian palm oil exports fell from 3.78 million tonnes in 2018 to 1.9 million in 2024.",
        "Pakistan became the second-largest export destination behind India.",
        "Domestic demand accounted for 67% of assessed, multi-year deforestation exposure.",
        "Peat subsidence generated approximately 148 million tonnes CO2 equivalent in 2024."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "Mapped Indonesian oil palm area reached 16.24 million hectares by 2019.",
        "About 3.09 million hectares of primary forest lost during 2001–2019 were ultimately converted to oil palm.",
        "Lower palm oil prices were statistically associated with less industrial plantation expansion and forest loss."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "Measured young Indonesian plantations were carbon sources while mature plantations showed net CO2 uptake.",
        "Evaluated first-rotation biodiesel scenarios produced no greenhouse gas savings after measured exchanges and forest conversion were included.",
        "Second rotations and planting on degraded land offered potential emission savings."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Indonesia's 2015 fires caused at least US$16.1 billion in estimated damage and losses across multiple activities.",
        "Local elites and plantation developers received about 85% of fire-conversion cashflow at sampled Riau sites.",
        "The loss estimate excluded regional and global losses and did not fully capture lasting health damage."
      ],
      "relevance_score": 0.88,
      "source_type": "international_organization"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Mean prenatal exposure to 1997 fire smoke was associated with approximately 3.4 centimetres lower height at age seventeen.",
        "Mechanical clearing produced higher modeled social net benefits than fire clearing.",
        "Simulations tested alternative assumptions about oil palm's share of fire-related pollution."
      ],
      "relevance_score": 0.85,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "The 2018 brief reports Indonesia and Malaysia supplied approximately 85% of global palm oil.",
        "Oil palm produced about 35% of vegetable oil using less than 10% of oil-crop land.",
        "Oil palm development accounted for at least half of Borneo's 2005–2015 deforestation.",
        "The brief reports palm oil impacts on at least 193 threatened species."
      ],
      "relevance_score": 0.9,
      "source_type": "international_organization"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "Researchers tested 52 tree islands within one industrial oil palm plantation in Jambi.",
        "Tree islands increased biodiversity and ecosystem multifunctionality relative to conventional plots.",
        "Tree enrichment did not reduce yields at the overall plantation-landscape scale."
      ],
      "relevance_score": 0.91,
      "source_type": "academic"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "Reduced management supported 33% more understory plant species than conventional management.",
        "Four-year cumulative yields did not differ among experimental treatments.",
        "Mechanical weeding increased profits by approximately 12% relative to herbicide treatment."
      ],
      "relevance_score": 0.93,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "Researchers monitored sixteen watersheds in a mature Riau oil palm landscape for one year.",
        "Low stream nutrient concentrations indicated no eutrophication under the observed mature-plantation and baseflow conditions.",
        "Organic fertilization generally reduced nitrogen and phosphorus transfers relative to mineral fertilizer."
      ],
      "relevance_score": 0.88,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "Riau simulations favored replanting 4% of existing plantation area annually for stable long-term output.",
        "Without additional yield improvement, that strategy could stabilize fresh fruit bunch production near 45 million tonnes annually.",
        "Yield improvement alone did not prevent ageing-related production declines."
      ],
      "relevance_score": 0.91,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "A ten-percentage-point increase in district oil palm land share corresponded to six-percentage-point faster poverty reduction during 2002–2015.",
        "The same land-share increase corresponded to 9% faster household expenditure growth.",
        "Expansion increased local public revenue alongside deforestation, fires, health problems and conflict."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "Market-oriented Kalimantan villages with low to moderate forest cover experienced improved socioeconomic welfare relative to comparison villages.",
        "Remote, forested villages with subsistence livelihoods experienced less favorable socioeconomic changes.",
        "Plantation villages generally showed slower social and environmental improvements during 2000–2014."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "A 2021 survey examined livelihood resilience among 248 Jambi oil palm smallholders.",
        "The sample included 15.7% classified as vulnerable and 13.7% classified as adaptive.",
        "Ageing palms, financing constraints and climatic pressures were identified as livelihood challenges."
      ],
      "relevance_score": 0.9,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "Investigators interviewed 120 workers at two Wilmar subsidiaries and three Indonesian suppliers.",
        "Reported abuses included hazardous child labour, forced labour and below-minimum pay.",
        "Three of the five investigated growers held RSPO certification.",
        "The investigation traced supply relationships to nine multinational buyers."
      ],
      "relevance_score": 0.96,
      "source_type": "ngo"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "Plantation worker risks included chemical exposure, insecure contracts and quota-based wages.",
        "Project interventions benefited 23,551 workers across palm oil and fish processing combined.",
        "An East Kalimantan dialogue supported plasma farmers' health-insurance enrolment and community access to a company clinic."
      ],
      "relevance_score": 0.85,
      "source_type": "international_organization"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "HRW found peatland plantation expansion without genuine consultation or adequate compensation in three West Kalimantan villages.",
        "Affected residents reported lost farmland, weakened food security and harassment.",
        "The investigated plantation operator was a subsidiary of a South Korean company."
      ],
      "relevance_score": 0.96,
      "source_type": "ngo"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "Only about 10% of roughly two million hectares allocated to Papuan oil palm concessions were being used.",
        "The licence review assessed 55 companies using legal and spatial indicators.",
        "Recommendations included revoking 33 expired licences and corrective action in 22 other cases."
      ],
      "relevance_score": 0.94,
      "source_type": "ngo"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "Counterfactual analysis estimated RSPO certification reduced plantation deforestation by 33% during 2001–2015.",
        "Certified areas contained less than 1% of the forest remaining within Indonesian oil palm plantations by 2015.",
        "No causal reduction was detected for peatland forest loss or active fires."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Commitment-linked concessions generally maintained annual forest clearing below 1% during 2018–2020.",
        "Difference-in-differences analysis found no additional deforestation reduction attributable to commitments in the evaluated period.",
        "The study traced ownership and purchasing relationships to identify covered concessions."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "Surveys covered 1,541 farm households in 73 Sumatran villages.",
        "None of the surveyed independent smallholders reported awareness of relevant sustainability restrictions.",
        "No price premium was found for selling to commitment-linked mills.",
        "Data limitations prevented a causal estimate of commitments' deforestation effects."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "Regulation 16/2025 revised mandatory ISPO certification across plantations, downstream industries and palm-based bioenergy.",
        "Plantation companies are covered from promulgation; smallholders receive a four-year transition.",
        "Downstream and bioenergy businesses receive a two-year transition.",
        "The framework includes environmental, labour, traceability and smallholder-assistance provisions."
      ],
      "relevance_score": 0.96,
      "source_type": "government"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Modeled European restrictions reduced Indonesian deforestation by approximately 21,374 hectares annually in a 2000–2015 counterfactual.",
        "Associated modeled emissions reductions were approximately 21.1 million tonnes CO2 annually.",
        "The model redirected 52% of high-deforestation palm oil otherwise destined for Europe to nonparticipating markets, including Indonesian domestic use."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "Oil palm and covered derivative products fall within EUDR scope.",
        "Operators must establish deforestation-free, legal origin through required due diligence.",
        "Suppliers outside the EU may need to provide production-location information to EU customers."
      ],
      "relevance_score": 0.88,
      "source_type": "government"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "Indonesia initiated DS593 against EU palm oil and palm-biofuel measures in December 2019.",
        "The panel report adopted in February 2025 found discriminatory administration and procedural deficiencies while rejecting several Indonesian claims.",
        "The dispute concerns renewable-energy and indirect-land-use-change measures, not the EUDR."
      ],
      "relevance_score": 0.93,
      "source_type": "international_organization"
    }
  ],
  "suggested_followup_queries": [
    "India Pakistan China Indonesian palm oil deforestation exposure",
    "Indonesia palm oil haze transboundary health impacts",
    "Indonesia Malaysia palm oil competition land use spillovers",
    "Indonesian smallholders European Union deforestation regulation compliance costs",
    "Indonesia palm oil export payments by buyer country"
  ]
}
```
