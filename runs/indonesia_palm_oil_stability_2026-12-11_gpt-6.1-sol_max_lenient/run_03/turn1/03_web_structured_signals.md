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
      "reason": "Largest foreign palm oil market in 2024; received 86.71% of Indonesia's crude palm oil export volume in 2023."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W1"
      ],
      "reason": "Named Indonesian palm oil export destination that overtook China in the reported foreign-market ranking."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W1"
      ],
      "reason": "Named foreign market for Indonesian palm oil, surpassed by Pakistan in the reported destination ranking."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1"
      ],
      "reason": "Destination for 1.9 million tonnes of Indonesian palm oil exports in 2024.",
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
      "country": "CHE",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W21"
      ],
      "reason": "Historical importer under sustainability-conditional preferences: 21 tonnes in 2022, with no qualifying imports under that arrangement in 2023–2024."
    }
  ],
  "spillover_systems": [
    {
      "country": "MYS",
      "kind": "proxy",
      "confidence": 0.85,
      "evidence": [
        "W6"
      ],
      "reason": "Global co-producer included as proxy competitor context: Indonesia and Malaysia supplied approximately 85% of palm oil in 2018. No specific Indonesian spillover effect is established."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Palm oil exports to India, which received 86.71% of Indonesia's crude palm oil export volume in 2023 and remained its largest foreign market in 2024.",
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
      "description": "Indonesian palm oil exports to Pakistan, which overtook China among foreign destinations.",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W1"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHN",
      "direction": "Indonesia → China",
      "description": "Indonesian palm oil exports to China, an identified foreign market.",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W1"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "European Union",
      "direction": "Indonesia → European Union",
      "description": "Palm oil exports declined from 3.78 million tonnes in 2018 to 1.9 million tonnes in 2024.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1"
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
      "target_country": "CHE",
      "direction": "Indonesia → Switzerland",
      "description": "Switzerland received 21 tonnes of Indonesian palm oil under sustainability-conditional preferential terms in 2022; no qualifying imports were recorded in 2023–2024.",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W21"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "India, Pakistan and China were destinations for Indonesian palm oil exports.",
        "Exports to the EU fell from 3.78 million tonnes in 2018 to 1.9 million tonnes in 2024.",
        "Domestic demand accounted for 67% of assessed deforestation exposure in 2024.",
        "Peat subsidence generated approximately 148 million tonnes CO2e in 2024."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "Indonesia produced 47.08 million tonnes of crude palm oil in 2023.",
        "Palm oil exports reached 27.54 million tonnes and US$24.01 billion in 2023.",
        "India received 86.71% of Indonesia's crude palm oil export volume.",
        "Smallholders managed 42.29% of Indonesia's oil palm plantation area."
      ],
      "relevance_score": 0.98,
      "source_type": "government"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "Oil palm expansion accelerated rural poverty reduction during 2002–2015.",
        "Higher agricultural labor returns principally explained household expenditure gains.",
        "Expansion increased local government revenues and public spending.",
        "Expansion also increased deforestation, forest fires, health problems and conflict."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "About 3.09 million hectares of Indonesian forest loss during 2001–2019 ultimately became oil palm plantations.",
        "Mapped oil palm area reached 16.24 million hectares in 2019.",
        "Industrial plantation expansion and forest loss correlated with palm oil prices."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Oil palm occupied approximately 7.8 million hectares of previously forested Indonesian land by 2020.",
        "Approximately 8.8 million hectares of cleared forest remained unused in 2020.",
        "Authors identify land banking for future palm oil production as a possible deforestation driver."
      ],
      "relevance_score": 0.93,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Indonesia and Malaysia supplied approximately 85% of global palm oil in 2018.",
        "Palm oil production affected at least 193 threatened species.",
        "Palm oil supplied about 35% of vegetable oil using less than 10% of oil-crop land.",
        "Replacing palm oil with other vegetable oils can increase land demand and biodiversity pressures."
      ],
      "relevance_score": 0.9,
      "source_type": "international_organization"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "First-rotation biodiesel emissions were estimated at approximately 216 g CO2e/MJ under business-as-usual management.",
        "Forest-conversion impacts made assessed first-rotation biodiesel more emission-intensive than fossil diesel.",
        "Second-rotation or degraded-land scenarios achieved modeled emissions savings of approximately 65% relative to fossil diesel.",
        "Open mill-effluent lagoons produced greater methane emissions than modeled biogas recovery."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "GHGSat detected three methane plumes or enhancements associated with Indonesian palm oil mills.",
        "One Indonesian methane plume was estimated at approximately 515 ± 303 kg per hour.",
        "Pond-reflectance artifacts complicated interpretation of some satellite methane signals."
      ],
      "relevance_score": 0.91,
      "source_type": "academic"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "Indonesia's 2015 fires caused at least US$16.1 billion in domestic losses.",
        "Peat drainage and conversion linked largely to palm oil production intensified persistent haze.",
        "Authorities reported more than 500,000 acute respiratory infection cases.",
        "Not all fires cleared land for oil palm."
      ],
      "relevance_score": 0.85,
      "source_type": "international_organization"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "Oil palm establishment increased modeled surface runoff by 21% in the Kais River watershed.",
        "Modeled sediment yield increased by 16.9%.",
        "Modeled total nitrogen rose 78% and total phosphorus approximately 144%."
      ],
      "relevance_score": 0.93,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "Tree islands increased biodiversity and ecosystem functioning in a Sumatran oil palm plantation.",
        "Tree enrichment did not reduce landscape-scale oil palm yield.",
        "Authors caution that plantation enrichment cannot substitute for protecting remaining forests."
      ],
      "relevance_score": 0.92,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "Improved agronomy increased smallholder fresh fruit bunch yields by approximately 40%.",
        "Farmer profits were approximately 20% higher than reference fields.",
        "Avoiding additional forest conversion was a proposed implication, not a measured outcome."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "Modeled intensification increased agricultural rents and weakened expected land savings.",
        "Land sparing occurred only under highly inelastic demand and extremely low prices.",
        "Authors recommend spatial planning and enforcement alongside yield improvements."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "Jambi household panels covered 2012–2018.",
        "Oil palm cultivation improved nutrition and dietary quality in surveyed smallholder households.",
        "Estimated spending on children's schooling increased by more than 30%."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "Indigenous communities in West Kalimantan and Jambi reported losing customary forests and livelihoods.",
        "The investigation identified inadequate consultation, weak legal protections and poor government oversight.",
        "Reported river pollution was not independently verified."
      ],
      "relevance_score": 0.96,
      "source_type": "ngo"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "Investigated Indonesian plantations supplying Wilmar showed child labor and forced-labor risks.",
        "Children as young as eight performed hazardous plantation work.",
        "Women frequently held casual jobs without pensions or adequate insurance."
      ],
      "relevance_score": 0.95,
      "source_type": "ngo"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "JAPBUSI and GAPKI established the JAGA SAWITAN social-dialogue forum in 2023.",
        "GAPKI established five plantation safe houses for at-risk women and children in 2023.",
        "The evaluation reports a negotiated palm oil sector minimum wage in 2024."
      ],
      "relevance_score": 0.85,
      "source_type": "international_organization"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "RSPO certification reduced estimated deforestation by 33% in studied Indonesian concessions.",
        "No causal certification effect was found on peatland forest loss or active fire detections.",
        "Certified areas held less than 1% of forests remaining within assessed Indonesian oil palm plantations by 2015."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "The assessment covered 36,311 villages during 2000–2018.",
        "Certification was associated with poverty reduction in initially market-oriented villages.",
        "Previously subsistence-oriented communities experienced approximately 11% lower combined well-being relative to comparable uncertified plantation villages."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Most surveyed producers had little awareness of corporate zero-deforestation commitments.",
        "Independent producers received limited targeted capacity building or price differentiation.",
        "Bottom-up farm traceability remained limited.",
        "Low deforestation also occurred outside committed companies' sourcing areas."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "Indonesia's export levies finance biodiesel subsidies and smallholder replanting.",
        "Indonesia increased its biodiesel blend to 40% in January 2025.",
        "Switzerland received 21 tonnes of Indonesian palm oil under preferential terms in 2022.",
        "No qualifying Swiss imports under that arrangement were recorded in 2023 or 2024."
      ],
      "relevance_score": 0.96,
      "source_type": "international_organization"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "Presidential Regulation 16/2025 took effect on March 19, 2025.",
        "Mandatory ISPO coverage extends to plantations, downstream palm oil industries and palm-based bioenergy.",
        "Downstream and bioenergy certification includes traceability requirements.",
        "Smallholders receive a four-year transition; downstream and bioenergy firms receive two years."
      ],
      "relevance_score": 0.94,
      "source_type": "government"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Relatively few independent Indonesian smallholders already supplied Europe as of the February 2025 report.",
        "Companies reported reorganizing refineries to segregate EU-compliant material.",
        "Land documentation and geolocation gaps created compliance obstacles.",
        "Findings concern anticipated EUDR risks and early responses, not measured postimplementation impacts."
      ],
      "relevance_score": 0.98,
      "source_type": "ngo"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "EUDR covers oil palm and derived products.",
        "Covered products must be legal and not originate from land deforested after December 31, 2020.",
        "Revised application dates are December 30, 2026 and June 30, 2027, depending on business category."
      ],
      "relevance_score": 0.85,
      "source_type": "government"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "Indonesia challenged EU and French palm oil biofuel measures in WTO dispute DS593.",
        "The panel found discriminatory administration and discriminatory French tax treatment.",
        "Indonesia did not establish that core measures were more trade-restrictive than necessary."
      ],
      "relevance_score": 0.92,
      "source_type": "international_organization"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia palm oil export volumes by destination 2025 2026",
    "Indonesia palm oil export earnings India Pakistan China",
    "Indonesian palm oil peat fires transboundary haze affected countries",
    "Indonesian smallholder EUDR traceability compliance costs field evidence",
    "Indonesia Malaysia palm oil sustainability policies trade diversion"
  ]
}
```
