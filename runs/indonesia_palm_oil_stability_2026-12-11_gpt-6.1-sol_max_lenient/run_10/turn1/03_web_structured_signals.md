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
        "W1"
      ],
      "reason": "Identified as Indonesia's largest foreign palm oil market."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1"
      ],
      "reason": "Identified as an Indonesian palm oil importer that overtook China as the second-largest foreign market."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W1"
      ],
      "reason": "Explicitly identified as an Indonesian palm oil market, overtaken by Pakistan for second place."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1"
      ],
      "reason": "Explicit destination bloc for Indonesian palm oil; shipments roughly halved between 2018 and 2024.",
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
      "confidence": 0.85,
      "evidence": [
        "W7"
      ],
      "reason": "Co-producer and competition-context proxy: IUCN's 2018 brief attributes 85% of palm oil production jointly to Indonesia and Malaysia, without establishing a bilateral spillover."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Palm oil exports from Indonesia to India, identified as the largest foreign market.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "PAK",
      "direction": "Indonesia → Pakistan",
      "description": "Palm oil exports from Indonesia to Pakistan, which overtook China as the second-largest foreign market.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHN",
      "direction": "Indonesia → China",
      "description": "Palm oil exports from Indonesia to China, explicitly identified as a foreign market.",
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
      "description": "Palm oil exports from Indonesia to the European Union; shipments roughly halved between 2018 and 2024.",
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
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "India was the largest foreign palm oil market; Pakistan overtook China for second place.",
        "Indonesian palm oil shipments to the European Union roughly halved during 2018–2024.",
        "Annual clearing for oil palm was approximately 32,000 hectares in 2024.",
        "Peat subsidence and burning represented 85% of assessed palm-sector emissions."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "The publication covers provincial oil palm area and production for 2025.",
        "Trade statistics are organized by Harmonized System codes and export destinations.",
        "Trade figures derive from Indonesian customs export and import documentation."
      ],
      "relevance_score": 0.85,
      "source_type": "government"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "The ministry reports US$28.84 billion in palm oil export earnings during January–October 2026.",
        "The productivity agenda aims to increase output without expanding cultivated area.",
        "The government states that mandatory B50 biodiesel began July 1, 2026.",
        "The government projects approximately 44.46 million tonnes CO2e in greenhouse-gas reductions."
      ],
      "relevance_score": 0.94,
      "source_type": "government"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "A ten-percentage-point increase in district oil palm area share corresponded to approximately six percentage points faster poverty reduction.",
        "Higher agricultural labor returns were the principal household welfare mechanism.",
        "Expansion increased local government revenues and spending.",
        "Expansion also increased deforestation, fires, some health problems and conflict."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Mapped Indonesian oil palm area reached 16.24 million hectares in 2019.",
        "Approximately 3.09 million hectares of forest loss during 2001–2019 ultimately became oil palm plantations.",
        "Industrial plantation expansion and forest loss were correlated with palm oil prices."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Oil palm occupied approximately 7.8 million hectares of previously cleared Indonesian forest by 2020.",
        "Approximately 8.8 million hectares of cleared forest remained unused in 2020.",
        "Delayed plantation establishment means immediate-conversion accounting misses some subsequent oil palm development."
      ],
      "relevance_score": 0.86,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "IUCN's 2018 brief identifies Indonesia and Malaysia as jointly supplying 85% of palm oil production.",
        "Oil palm supplied approximately 35% of vegetable oil using less than 10% of oil-crop land.",
        "IUCN identified at least 193 threatened species affected by palm oil production.",
        "Replacing palm oil with lower-yielding oils could increase land demand and shift biodiversity damage elsewhere."
      ],
      "relevance_score": 0.91,
      "source_type": "international_organization"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "Jambi plantation greenhouse-gas measurements informed a palm biodiesel lifecycle assessment.",
        "A first-rotation forest-conversion scenario on mineral soil emitted an estimated 216 grams CO2e per megajoule.",
        "Second-rotation or previously degraded-land scenarios could deliver savings relative to fossil diesel.",
        "Capturing methane from mill effluent was identified as a mitigation option."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "Indonesia accounted for 73% of assessed Southeast Asian peat-swamp and mangrove conversion emissions during 2001–2022.",
        "Oil palm and tree plantations were major wetland replacement uses in Indonesia and Malaysia.",
        "Wetland conservation and restoration could mitigate approximately 54% of regional forestry and land-use emissions.",
        "The emissions totals cover multiple land uses, not palm oil alone."
      ],
      "relevance_score": 0.82,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "Kais watershed modeling estimated 21% higher surface runoff following oil palm establishment.",
        "Modeled sediment yield increased by 16.9%.",
        "Modeled total nitrogen and phosphorus increased by 78% and 144%, respectively."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "A five-year Indonesian experiment tested 52 native-tree islands within an oil palm landscape.",
        "Tree islands improved biodiversity and ecosystem multifunctionality relative to monoculture controls.",
        "Enrichment did not reduce landscape-scale oil palm yield.",
        "The authors state that plantation restoration cannot replace protection of remaining forests."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "Modeled yield increases raised agricultural rents and generally failed to prevent cropland expansion.",
        "Land sparing appeared only under strongly inelastic demand and extremely low modeled prices.",
        "Approximately 0.32 million hectares spared were counterbalanced by 1.04 million hectares of new plantations."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "RSPO certification reduced estimated deforestation by 33% during the historical study period.",
        "No causal effect was detected on peatland forest clearance or active fire detections.",
        "Certified areas contained less than 1% of forest remaining within Indonesian plantations in 2015."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "Counterfactual comparisons covered 36,311 Indonesian villages during 2000–2018.",
        "Certification was associated with poverty reduction in previously market-oriented villages.",
        "Comparable poverty benefits were absent in previously subsistence-oriented villages."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "Independent smallholders supplied approximately one-third of regional production but only 7% of certified-mill inputs.",
        "Only 36% of certified mills ever purchased from independent smallholders.",
        "The study found no evidence that mills actively expelled independent suppliers after certification."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "Research combined 1,541 household surveys with 53 supply-chain actor interviews across a study covering 73 Sumatran villages.",
        "Only four of 38 interviewed intermediaries had even partial knowledge of zero-deforestation commitments.",
        "Deforestation in committed firms' sourcing villages was low but similar to patterns elsewhere.",
        "Farmer support, traceability and price incentives were weak or largely absent."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "The Perspective argues that independent smallholder livelihoods can improve without additional deforestation.",
        "Recommended support includes secure land rights, quality seedlings, credit and favorable mill access.",
        "The article discusses customary ownership and traceability challenges under European deforestation rules."
      ],
      "relevance_score": 0.93,
      "source_type": "academic"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "The 2025 regional worker-led survey included 1,072 palm oil workers in Jambi and East Kalimantan.",
        "One-quarter of Bungo respondents reported salaries more than Rp100,000 below the minimum.",
        "Meeting nominal wage minima did not reliably prevent hardship in remote East Kalimantan."
      ],
      "relevance_score": 0.94,
      "source_type": "ngo"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "Exploratory fieldwork covered plantation communities in Central Kalimantan and North Sumatra.",
        "The 2016 report estimated up to five million children potentially affected as workers' dependents.",
        "Reported risks included weak maternity protection, inadequate childcare and schooling barriers."
      ],
      "relevance_score": 0.92,
      "source_type": "international_organization"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "PT Sintang Raya is a subsidiary of South Korea's Daesang Corporation.",
        "HRW documented inadequate consultation and compensation in three West Kalimantan villages.",
        "The report links peat drainage and plantation conversion to carbon releases and livelihood losses.",
        "Residents opposing expansion described harassment, intimidation and prosecutions."
      ],
      "relevance_score": 0.94,
      "source_type": "ngo"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "The Papua oil palm license review assessed legal and spatial compliance for 55 companies.",
        "Recommendations included revoking 33 expired licenses and requiring corrective action from 22 companies.",
        "Only approximately 10% of two million hectares granted as concessions were being used in 2023."
      ],
      "relevance_score": 0.93,
      "source_type": "ngo"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "USDA forecast Indonesian palm biodiesel production of 17.6 billion liters in 2026.",
        "Palm biodiesel exports were expected to approach zero as domestic mandates took priority.",
        "Export levies finance biodiesel subsidies, research, replanting and promotion.",
        "Subsidy payments exceeded collections, reducing the fund balance to approximately US$1.1 billion by December 2025."
      ],
      "relevance_score": 0.94,
      "source_type": "government"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Higher biodiesel penetration showed positive short-run growth associations with diminishing returns.",
        "The biodiesel–crude palm oil export interaction showed negative GDP associations.",
        "Fiscal simulations found export-levy receipts insufficient for subsidies in several scenarios."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "The broader forest-concession moratorium avoided an estimated 67.8–86.9 million tonnes of emissions during 2011–2018.",
        "The analysis found no meaningful peatland effect.",
        "Norway's agreed US$5-per-tonne rate implied a mitigation valuation of US$339–434.5 million."
      ],
      "relevance_score": 0.78,
      "source_type": "academic"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "EUDR covers oil palm products entering or leaving the EU market.",
        "Covered products require deforestation-free status, producing-country legality and due-diligence documentation.",
        "Non-EU suppliers may need to provide production-location information to EU customers.",
        "Listed application dates are December 30, 2026 for large and medium businesses and June 30, 2027 for most micro and small businesses."
      ],
      "relevance_score": 0.92,
      "source_type": "government"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia palm oil destination customs export volumes 2026",
    "Indonesia palm oil importer deforestation footprints India Pakistan China",
    "Indonesia palm oil EUDR smallholder compliance costs 2026",
    "Indonesia palm oil transboundary haze impacts Malaysia",
    "Indonesia B50 biodiesel full lifecycle peatland emissions"
  ]
}
```
