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
      "reason": "Identified as Indonesia's largest foreign palm oil market; industry data report declining export volumes to India in 2025."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2"
      ],
      "reason": "Pakistan overtook China as a foreign market for Indonesian palm oil; exports to Pakistan increased in 2025."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2"
      ],
      "reason": "A named destination for Indonesian palm oil, with higher export volumes reported in 2025."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2"
      ],
      "reason": "Receives Indonesian palm oil; shipments declined between 2018 and 2024, with another volume decline reported for 2025.",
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
      "confidence": 0.98,
      "evidence": [
        "W2"
      ],
      "reason": "Explicitly named as a destination where Indonesian palm oil-sector export volumes increased in 2025."
    },
    {
      "country": "USA",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W2"
      ],
      "reason": "Explicitly named as a destination where Indonesian palm oil-sector export volumes declined in 2025."
    }
  ],
  "spillover_systems": [
    {
      "country": "MYS",
      "kind": "proxy",
      "confidence": 0.95,
      "evidence": [
        "W7",
        "W8"
      ],
      "reason": "A dominant palm oil co-producer with Indonesia and a modeled beneficiary of Indonesian peatland restoration. The fire-health evidence covers multiple land uses, not palm oil alone."
    },
    {
      "country": "SGP",
      "kind": "proxy",
      "confidence": 0.94,
      "evidence": [
        "W7"
      ],
      "reason": "The Indonesian peatland-restoration model identifies health benefits in Singapore; the underlying fire analysis is not palm-oil-specific."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Palm oil exports from Indonesia to India, identified as Indonesia's largest foreign market.",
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
      "description": "Indonesian palm oil exports to Pakistan; reported export volumes increased in 2025.",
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
      "description": "Indonesian palm oil exports to China; reported export volumes increased in 2025.",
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
      "description": "Indonesian palm oil-sector exports to Bangladesh increased in 2025.",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W2"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "USA",
      "direction": "Indonesia → United States",
      "description": "Indonesian palm oil-sector exports to the United States declined in 2025.",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W2"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "Domestic consumption represented 53% of 2024 production and 67% of assessed historical deforestation exposure.",
        "India was the largest foreign market; Pakistan overtook China.",
        "Indonesian shipments to the European Union fell to 1.9 million tonnes in 2024.",
        "Peat subsidence generated an estimated 148 million tonnes of CO2 equivalent in 2024."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "Indonesia's covered palm-product exports reached 32.343 million tonnes and US$35.87 billion in 2025.",
        "Export volumes increased to China, Malaysia, Bangladesh and Pakistan in 2025.",
        "Export volumes declined to India, the European Union and the United States in 2025.",
        "Domestic biodiesel use reached 12.704 million tonnes following the increase to B40 blending."
      ],
      "relevance_score": 0.94,
      "source_type": "industry"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "Indonesia banned crude palm oil and many derivatives from April 28 to May 23, 2022.",
        "Export restrictions can reduce domestic producer prices while increasing global volatility and importer costs.",
        "The World Bank recommends targeted protection rather than broadly distortive trade restrictions."
      ],
      "relevance_score": 0.85,
      "source_type": "international_organization"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "Mapped Indonesian oil palm plantation area reached 16.24 million hectares in 2019.",
        "Of 2001–2019 old-growth forest loss, 3.09 million hectares eventually became oil palm plantations.",
        "Lower palm oil prices correlated with reduced industrial planting and forest loss."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Oil palm occupied 7.8 million hectares of land cleared during 1991–2020 by the end of that period.",
        "Approximately 8.8 million hectares of cleared land remained unused in 2020.",
        "Oil palm was the most common subsequent productive use of initially idle cleared land."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Oil palm replaced approximately 0.86 million hectares of Indonesian peat swamp forest during 2001–2022.",
        "Indonesia's assessed peat-swamp and mangrove conversion emissions averaged approximately 504.7 million tonnes CO2 equivalent annually across multiple land uses.",
        "Drained peat soils produce persistent emissions beyond the initial forest clearance."
      ],
      "relevance_score": 0.91,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "Six major Indonesian fire events during 2004–2015 had estimated combined costs of US$93.9 billion.",
        "Modeled restoration of 2.49 million hectares could have prevented approximately 12,000 premature deaths from the 2015 fires.",
        "Modeled health benefits of Indonesian peatland restoration extend to Malaysia and Singapore.",
        "The analysis covers multiple land uses, with some restoration areas overlapping oil palm concessions."
      ],
      "relevance_score": 0.9,
      "source_type": "academic"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "The 2018 brief identifies Indonesia and Malaysia as jointly supplying 85% of global palm oil.",
        "The brief reports at least 193 threatened species affected by palm oil production globally.",
        "Replacing palm oil with lower-yielding vegetable oils risks displacing biodiversity damage elsewhere."
      ],
      "relevance_score": 0.94,
      "source_type": "international_organization"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "A five-year Sumatra plantation experiment established 52 tree islands.",
        "Tree islands increased overall biodiversity and ecosystem functioning relative to conventional monoculture.",
        "Enrichment did not reduce oil palm yield at the overall experimental landscape scale."
      ],
      "relevance_score": 0.92,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "Kais River watershed modeling estimated 21% more surface runoff and 16.9% more sediment after oil palm establishment.",
        "Modeled total nitrogen and phosphorus increased by 78% and 144%, respectively.",
        "The findings concern one West Papua watershed rather than nationwide measured changes."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "A Bangka biogas facility reduced palm oil mill effluent chemical oxygen demand by up to 91%.",
        "Estimated greenhouse-gas reductions were 1,131 tonnes CO2 equivalent per month.",
        "The case-study financial assessment found negative net present value and a 6.75% internal rate of return."
      ],
      "relevance_score": 0.88,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "The study used Jambi farm-household panel data collected during 2012–2018.",
        "Oil palm cultivation increased estimated consumption-based household living standards by 13% on average.",
        "Lower labour requirements enabled income diversification and reduced downside economic risk among adopters."
      ],
      "relevance_score": 0.92,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "The analysis assessed multidimensional village welfare in Kalimantan during 2000–2014.",
        "Market-oriented villages tended to gain socioeconomically, while remote forest-dependent villages tended toward worse outcomes.",
        "Oil palm villages generally experienced less favorable changes in social and environmental well-being."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "Two plantation investigations documented inadequate consultation and losses of Indigenous land and livelihoods.",
        "Iban Dayak and Orang Rimba communities reported harms affecting food, water and cultural identity.",
        "Women faced distinct losses of access to food sources and culturally important materials."
      ],
      "relevance_score": 0.95,
      "source_type": "ngo"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "The guide cites more than six million Indonesian plantation and mill workers in 2018.",
        "Inspection checklists cover wages, occupational safety, child labour, forced labour and freedom of association.",
        "Remote plantations and limited inspection capacity complicate labour-law enforcement."
      ],
      "relevance_score": 0.9,
      "source_type": "international_organization"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "Historical sustainability certification was associated with a 33% reduction in deforestation.",
        "No detectable causal effects were found for peatland forest loss or active fire detection.",
        "Certified areas held less than 1% of remaining forest inside Indonesia's oil palm plantation estate by 2015."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "Researchers surveyed 1,541 non-industrial farm households across 73 Sumatra villages.",
        "Independent smallholders were less well served by certification-based engagement than tied smallholders.",
        "Commitment awareness, traceability, training and price differentiation were weak.",
        "Evidence of active exclusion from markets with zero-deforestation commitments was limited."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "Indonesia doubled replanting support to IDR 60 million per hectare in 2024.",
        "Scenario analysis estimated that farmers may need 7–8 years to recover replanting-related income losses.",
        "Land-documentation and farmer-group requirements create barriers to replanting support."
      ],
      "relevance_score": 0.92,
      "source_type": "academic"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "Only about 10% of roughly two million hectares allocated to oil palm concessions in Tanah Papua was being used.",
        "Authorities recommended revoking 33 expired licences and corrective actions for 22 other companies.",
        "Licence revocation alone does not resolve subsequent land tenure or customary-rights restitution."
      ],
      "relevance_score": 0.94,
      "source_type": "ngo"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Presidential Regulation 16/2025 covers palm plantations, downstream industries and bioenergy businesses.",
        "Certification requirements apply to smallholders and companies.",
        "The framework includes environmental management, biodiversity conservation and community empowerment."
      ],
      "relevance_score": 0.92,
      "source_type": "database"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "The EU deforestation-free products framework covers palm oil and requires plot-level traceability.",
        "Application dates are December 30, 2026, and June 30, 2027, depending on operator size.",
        "Country risk benchmarking influences due-diligence obligations and checks."
      ],
      "relevance_score": 0.91,
      "source_type": "government"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "Indonesia challenged EU palm oil and palm-based biofuel measures in WTO dispute DS593.",
        "The panel report was adopted on February 24, 2025.",
        "The panel recognized legitimate environmental objectives but found discriminatory design or implementation features."
      ],
      "relevance_score": 0.95,
      "source_type": "international_organization"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Indonesia increased its biodiesel blending mandate to B50 in July 2026.",
        "Biodiesel subsidies exceeded palm oil export levy collections, reducing the plantation fund balance.",
        "Indonesian palm biodiesel did not meet the US Renewable Fuel Standard's 20% minimum greenhouse-gas savings threshold.",
        "Declared palm oil mill effluent exports fell from 1.5 million tonnes in 2024 to 22,000 tonnes in 2025."
      ],
      "relevance_score": 0.95,
      "source_type": "government"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "Biodiesel-focused palm expansion scenarios through 2030 involved 4.85–8.55 million hectares of modeled land conversion.",
        "Associated modeled oil palm emissions ranged from 360 to 3,753 million tonnes CO2 equivalent.",
        "Food and bioenergy production goals competed for overlapping potential land areas."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "The URL indicates a page about Indonesian palm oil domestic demand."
      ],
      "relevance_score": 0.2,
      "source_type": "other"
    }
  ],
  "suggested_followup_queries": [
    "Indonesian palm oil exports India Pakistan deforestation exposure 2025",
    "Indonesia palm oil fire pollution Malaysia Singapore attribution",
    "Indonesia palm oil smallholder EU traceability compliance costs",
    "Indonesia palm oil labour rights independent worker surveys",
    "Indonesia ISPO 2025 certification verified deforestation emissions outcomes"
  ]
}
```
