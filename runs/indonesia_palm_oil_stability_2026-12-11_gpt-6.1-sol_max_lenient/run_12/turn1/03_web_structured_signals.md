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
        "W3"
      ],
      "reason": "Explicitly identified as Indonesia's largest palm oil export destination; industry statistics report declining shipments in 2025."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W3"
      ],
      "reason": "A leading destination for Indonesian palm oil, with increased exports reported in 2025."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W3"
      ],
      "reason": "A leading destination for Indonesian palm oil, with increased exports reported in 2025."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W3"
      ],
      "reason": "An explicit destination bloc for Indonesian palm oil; shipments declined between 2018 and 2024, with another decline reported in 2025.",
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
      "country": "BGD",
      "kind": "direct",
      "confidence": 0.97,
      "evidence": [
        "W3"
      ],
      "reason": "Industry statistics explicitly report increased Indonesian palm-product exports to Bangladesh in 2025."
    },
    {
      "country": "USA",
      "kind": "direct",
      "confidence": 0.97,
      "evidence": [
        "W3"
      ],
      "reason": "Industry statistics explicitly report declining Indonesian palm-product exports to the United States in 2025."
    }
  ],
  "spillover_systems": [
    {
      "country": "MYS",
      "kind": "proxy",
      "confidence": 0.7,
      "evidence": [
        "W6"
      ],
      "reason": "Co-producer competition proxy: the 2018 global brief attributes about 85% of palm oil supply jointly to Indonesia and Malaysia. It does not establish measured Indonesia-driven spillover impacts."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Indonesian palm oil exports to India, identified as the largest export destination; industry reports indicate shipments declined in 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "PAK",
      "direction": "Indonesia → Pakistan",
      "description": "Indonesian palm oil and related palm-product exports to Pakistan; industry reports indicate exports increased in 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHN",
      "direction": "Indonesia → China",
      "description": "Indonesian palm oil and related palm-product exports to China; industry reports indicate exports increased in 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "European Union",
      "direction": "Indonesia → European Union",
      "description": "Indonesian palm oil shipments to the European Union fell from 3.78 million tonnes in 2018 to 1.9 million tonnes in 2024.",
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
      "target_country": "BGD",
      "direction": "Indonesia → Bangladesh",
      "description": "Indonesian palm-product exports to Bangladesh increased in 2025, according to industry statistics.",
      "kind": "direct",
      "confidence": 0.97,
      "evidence": [
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "USA",
      "direction": "Indonesia → United States",
      "description": "Indonesian palm-product exports to the United States declined in 2025, according to industry statistics.",
      "kind": "direct",
      "confidence": 0.97,
      "evidence": [
        "W3"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "Indonesia exported palm oil to India, Pakistan, China and the European Union.",
        "Domestic consumption represented 53% of production and 67% of attributed historical deforestation exposure in 2024.",
        "Annual industrial palm-related deforestation was 32,000 hectares in 2024.",
        "Land-use change, peat subsidence and peat burning generated an estimated annual average of 215 million tonnes CO2-equivalent during 2015–2024."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "Jakarta post forecasts Indonesian palm oil production of 45.2 million tonnes for 2026/27.",
        "Exports are forecast to fall 20% to 20 million tonnes in 2026/27.",
        "India, Pakistan and China are expected to remain the main export destinations.",
        "Forecast domestic consumption of 25.3 million tonnes assumes continuation of B50 biodiesel policy."
      ],
      "relevance_score": 0.92,
      "source_type": "government"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "Industry-reported Indonesian palm-product exports totaled 32.343 million tonnes in 2025.",
        "Reported export revenue reached US$35.87 billion in 2025.",
        "Exports to China, Malaysia, Bangladesh and Pakistan increased in 2025.",
        "Exports to India, the European Union and the United States declined in 2025."
      ],
      "relevance_score": 0.94,
      "source_type": "industry"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "Mapped Indonesian oil palm area reached 16.24 million hectares in 2019.",
        "Approximately 3.09 million hectares of forest lost during 2001–2019 ultimately became oil palm.",
        "Lower palm oil prices were associated with less industrial plantation expansion and forest loss."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "During 2002–2015, a ten-percentage-point increase in district oil palm land share corresponded to roughly six percentage points faster poverty reduction.",
        "Higher agricultural labour returns principally explained household expenditure gains.",
        "Expansion increased local government revenues and public spending.",
        "Expansion also increased deforestation, fires, some health problems and conflict."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Global 2018 context: Indonesia and Malaysia together supplied about 85% of palm oil.",
        "Oil palm supplied about 35% of vegetable oil using less than 10% of land allocated to oil crops.",
        "Palm oil production affected at least 193 threatened species.",
        "Substituting lower-yielding vegetable oils could increase land requirements and displace biodiversity damage."
      ],
      "relevance_score": 0.87,
      "source_type": "international_organization"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "First-rotation palm biodiesel following forest conversion on mineral soils was estimated at 216 grams CO2-equivalent per megajoule.",
        "Land conversion contributed approximately 156 grams CO2-equivalent per megajoule.",
        "Second rotations or planting on degraded land could improve greenhouse gas performance.",
        "Insufficient measurements prevented a complete peat-based biodiesel life-cycle assessment."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "Indonesia's 2015 fires burned 2.6 million hectares, approximately one-third on peat.",
        "Palm oil production was a substantial driver of peat drainage and conversion that intensified haze.",
        "National fire damages and losses were estimated at least US$16.1 billion.",
        "The loss estimate covers the overall fire event, not palm oil alone, and excludes impacts outside Indonesia."
      ],
      "relevance_score": 0.93,
      "source_type": "international_organization"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "Modeling in Indonesia's Kais River watershed estimated 21% more surface runoff following oil palm development.",
        "Modeled sediment yields increased 16.9%.",
        "Modeled total nitrogen and phosphorus increased 78% and 144%, respectively.",
        "The estimates concern one West Papuan catchment rather than national plantation conditions."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "A five-year Sumatra experiment established 52 tree islands within an industrial oil palm plantation.",
        "Tree islands enhanced biodiversity and ecosystem functioning.",
        "Landscape-scale palm yield did not decline significantly.",
        "The authors warn that plantation enrichment must not replace protection of remaining forests."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "The 2001–2015 evaluation estimated that RSPO certification reduced deforestation by 33%.",
        "Certified areas contained less than 1% of forest remaining inside Indonesian oil palm plantations by 2015.",
        "No causal reduction in peatland forest loss or active fire detections was detected."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "The supply-chain dataset covers 2,644 concessions, 1,222 mills and 75 refineries.",
        "Concessions linked to committed companies generally cleared less than 1% of forest annually.",
        "The 2018–2020 analysis detected no additional deforestation reduction attributable to commitments because uncommitted concessions experienced comparable declines.",
        "The authors caution that spillovers to uncommitted companies could understate wider benefits."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "Surveys covered 1,541 producer households in 73 villages in Aceh and South Sumatra.",
        "Smallholder policy awareness, farm traceability and differentiated prices were weak.",
        "Only four of 38 interviewed intermediaries had partial knowledge of zero-deforestation commitments.",
        "Village deforestation patterns were broadly similar inside and outside committed companies' sourcing zones."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "The certification analysis followed 36,311 Indonesian villages during 2000–2018.",
        "Certification was associated with improved poverty outcomes in market-oriented but not previously subsistence-oriented communities.",
        "Combined socioeconomic and socioecological indicators declined about 11% in the subsistence group relative to comparable uncertified villages.",
        "Adverse indicators included conflict, low-wage agricultural employment and water or air pollution."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "Indonesian replanting support doubled from IDR30 million to IDR60 million per hectare in 2024.",
        "Only 326,308 hectares had been approved for support by 2023.",
        "Scenario analysis estimated approximately 30% higher long-term profitability from subsidized replanting at age 25.",
        "Seven-to-eight-year income recovery periods and tenure-related administrative barriers deter replanting."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "Actual yields reached 62% of attainable yields in large plantations and 53% in smallholder plantations on mineral soils.",
        "2018–2035 scenarios combining intensification with targeted lower-carbon expansion could save approximately 2.6 million hectares of forests and peatlands.",
        "The scenarios project 732 million tonnes CO2-equivalent in cumulative avoided emissions relative to historical-trend development."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "The Bank Indonesia-hosted working paper models B50, B60 and B70 scenarios and represents its authors' views rather than an official institutional position.",
        "Foregone palm oil export earnings exceed diesel import savings under the model's assumptions.",
        "Modeled real GDP effects range from minus 0.54% for B50 to minus 0.78% for B70.",
        "Forest and peat conversion can undermine claimed biodiesel emissions benefits."
      ],
      "relevance_score": 0.95,
      "source_type": "government"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "The ILO evaluation covers a palm oil workers' rights project in Indonesia and Malaysia.",
        "Training strengthened negotiation, mediation, occupational-safety awareness and collective bargaining.",
        "Women were concentrated in temporary or informal work and faced barriers to union leadership.",
        "The intervention evaluation does not provide nationally representative labour-abuse prevalence estimates."
      ],
      "relevance_score": 0.93,
      "source_type": "international_organization"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "The investigation examines two plantation developments affecting Indigenous communities in West Kalimantan and Jambi.",
        "The report documents customary forest loss, displacement and inadequate consultation.",
        "Women experienced additional resource-collection burdens and disruption of cultural practices.",
        "Residents' water-contamination accounts are distinguished from independently verified pollution measurements."
      ],
      "relevance_score": 0.98,
      "source_type": "ngo"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Tanah Papua retained approximately 34 million hectares of forest in 2023.",
        "Companies used about 10% of roughly two million hectares allocated as oil palm concessions.",
        "License review validated the status of 55 companies.",
        "License withdrawals do not by themselves establish Indigenous land restitution or long-term forest protection."
      ],
      "relevance_score": 0.95,
      "source_type": "ngo"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "Indonesian crude palm oil exports face a variable export duty and an additional levy.",
        "Levy revenues support biodiesel subsidies, smallholder replanting and other sector programmes.",
        "Export taxes restrain domestic palm oil prices, benefiting consumers while creating negative market-price support for producers."
      ],
      "relevance_score": 0.93,
      "source_type": "international_organization"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "EUDR covers oil palm and requires relevant products to be deforestation-free and legally produced.",
        "Production-plot geolocation and digital documentation are required.",
        "The deforestation cutoff is December 31, 2020.",
        "Displayed application deadlines are December 30, 2026 for large and medium enterprises and June 30, 2027 for most micro and small enterprises."
      ],
      "relevance_score": 0.92,
      "source_type": "government"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Indonesia challenged EU palm oil and palm-based biofuel measures in WTO dispute DS593.",
        "The panel report was adopted on February 24, 2025.",
        "The panel recognized legitimate environmental objectives but found discriminatory administration and transparency failures.",
        "The agreed implementation period expired on February 24, 2026."
      ],
      "relevance_score": 0.96,
      "source_type": "international_organization"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "RSPO reports global certified palm oil sales of 16.2 million tonnes in 2025, approximately 20% of global supply.",
        "Reported member potential capacity of 31.4 million tonnes is not certified sales or an achieved 40% certified market share.",
        "The report cites legal protection for more than 8,300 hectares through a Bumitama project in West Kalimantan.",
        "RSPO reports US$7.9 million in global independent-smallholder credit-sales earnings in 2025."
      ],
      "relevance_score": 0.86,
      "source_type": "industry"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "The supplied result contains a European Commission EUDR URL with a Portuguese language-preference parameter but no summary text."
      ],
      "relevance_score": 0.1,
      "source_type": "government"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia 2026 palm oil exports destination customs statistics",
    "Indonesian palm oil transboundary haze country specific health costs",
    "EUDR Indonesian smallholders compliance costs market exclusion evidence",
    "Indonesia Malaysia palm oil competition trade diversion impacts",
    "Indonesian palm oil foreign bank financing country origins"
  ]
}
```
