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
        "W2",
        "W23"
      ],
      "reason": "Identified as Indonesia's largest palm oil export destination and retained among principal destinations in the 2026/27 forecast."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2",
        "W23"
      ],
      "reason": "Explicit palm oil buyer that overtook China as an export destination; shipments increased in 2025."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2",
        "W23"
      ],
      "reason": "Explicit Indonesian palm oil destination, with increased shipments reported for 2025."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2"
      ],
      "reason": "Explicit palm oil buyer, purchasing 1.9 million tonnes in 2024; the trade sources identify the union rather than individual member destinations.",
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
      "kind": "proxy",
      "confidence": 0.94,
      "evidence": [
        "W2"
      ],
      "reason": "Receives Indonesian exports in aggregated palm-derived product categories; shipments increased in 2025."
    },
    {
      "country": "USA",
      "kind": "proxy",
      "confidence": 0.94,
      "evidence": [
        "W2"
      ],
      "reason": "Receives Indonesian exports in aggregated palm-derived product categories; shipments declined in 2025."
    }
  ],
  "spillover_systems": [],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Indonesian palm oil exports to India, identified as the largest destination; industry estimates report declining shipments in 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2",
        "W23"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "PAK",
      "direction": "Indonesia → Pakistan",
      "description": "Indonesian palm oil exports to Pakistan; industry estimates report increased shipments in 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2",
        "W23"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHN",
      "direction": "Indonesia → China",
      "description": "Indonesian palm oil exports to China; industry estimates report increased shipments in 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
        "W2",
        "W23"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "European Union",
      "direction": "Indonesia → European Union",
      "description": "Indonesian palm oil exports to the European Union; purchases declined from 3.78 million tonnes in 2018 to 1.9 million in 2024.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1",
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
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "BGD",
      "direction": "Indonesia → Bangladesh",
      "description": "Indonesian palm-derived exports to Bangladesh increased in 2025; the reporting categories extend beyond palm oil alone.",
      "kind": "proxy",
      "confidence": 0.94,
      "evidence": [
        "W2"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "USA",
      "direction": "Indonesia → United States",
      "description": "Indonesian palm-derived exports to the United States declined in 2025; the reporting categories extend beyond palm oil alone.",
      "kind": "proxy",
      "confidence": 0.94,
      "evidence": [
        "W2"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "India remained Indonesia's largest palm oil export destination; Pakistan overtook China.",
        "EU purchases declined from 3.78 million tonnes in 2018 to 1.9 million in 2024.",
        "Domestic consumption represented 53% of 2024 production and was attributed 67% of associated historical deforestation exposure.",
        "Direct deforestation for palm oil was approximately 32,000 hectares in 2024."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "Indonesian palm-derived exports reached 32.343 million tonnes in 2025.",
        "Export earnings reached US$35.87 billion in 2025.",
        "Shipments rose to Bangladesh, China and Pakistan but fell to India, EU27 and the United States.",
        "Combined crude palm oil and palm kernel oil production reached 56.553 million tonnes in 2025."
      ],
      "relevance_score": 0.95,
      "source_type": "industry"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "Indonesia's mapped oil palm area reached 16.24 million hectares by 2019.",
        "Approximately 3.09 million hectares of primary forest lost during 2001–2019 ultimately became oil palm plantations.",
        "Lower palm oil prices correlated with reduced industrial plantation expansion and forest loss."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "The 2018 global assessment reported palm oil impacts on at least 193 threatened species.",
        "Oil palm productivity can reach nine times that of other major oil crops.",
        "Indiscriminate substitution with other vegetable oils could increase land demand."
      ],
      "relevance_score": 0.76,
      "source_type": "international_organization"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "First-rotation palm biodiesel offered no greenhouse gas savings over fossil diesel when complete production cycles and forest conversion were included.",
        "Mature peat plantations had approximately seven times the ecosystem greenhouse impact of mineral-soil plantations.",
        "Second-rotation plantations and cultivation on degraded land offered better emissions-reduction prospects."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Estimated losses from Indonesia's 2015 fires reached US$28 billion; the assessment was not exclusive to oil palm.",
        "Restoring 2.49 million hectares of peatland was estimated to cost US$3.2–7 billion.",
        "Modeled restoration before the 2015 fires could have reduced carbon dioxide emissions by 18% and prevented approximately 12,000 premature deaths."
      ],
      "relevance_score": 0.78,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "Kais River watershed simulations estimated a 21% increase in surface runoff following plantation development.",
        "Modeled sediment yields increased 16.9%, total nitrogen 78% and total phosphorus 144%.",
        "Results were watershed-model estimates under stated assumptions, not nationwide experimental pollution measurements."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "A five-year Sumatra experiment established 52 tree islands within a 140-hectare oil palm plantation.",
        "Tree islands improved overall biodiversity and ecosystem functioning.",
        "Yields inside islands averaged 24% lower, but no statistically significant broader-scale yield reduction was detected."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "Ten percentage points more district land under oil palm corresponded to approximately six percentage points faster poverty reduction during 2002–2015.",
        "The same cultivation increase corresponded to roughly 9% faster household expenditure growth.",
        "Expansion was also associated with deforestation, forest fires, certain health problems and conflict."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "Market-integrated Kalimantan villages experienced improved socioeconomic outcomes relative to matched villages without oil palm development.",
        "Remote, forest-rich subsistence villages experienced worse outcomes relative to matched controls.",
        "Oil palm villages showed slower improvement in social and environmental well-being."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "Investigated Indigenous communities in West Kalimantan and Jambi reported losses of forests, farmland, clean water and livelihood resources.",
        "The report identified inadequate consultation, disputed compensation and involuntary displacement.",
        "Recommendations included customary land-rights recognition and human-rights due diligence by downstream buyers."
      ],
      "relevance_score": 0.96,
      "source_type": "ngo"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "Researchers interviewed 120 workers on Indonesian Wilmar subsidiary and supplier plantations.",
        "Reported abuses included hazardous child labor, coercive targets, wages below legal minima and toxic chemical exposure.",
        "Certification and corporate commitments did not reliably prevent abuses in the investigated operations during 2015–2016."
      ],
      "relevance_score": 0.95,
      "source_type": "ngo"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "The 2021–2024 project covered both palm oil and fishing in Indonesia.",
        "Reported interventions reached 23,551 workers across both sectors, including 10,077 women.",
        "An East Kalimantan case helped plasma farmers access health insurance and nearby communities access company-clinic services."
      ],
      "relevance_score": 0.79,
      "source_type": "international_organization"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "Improved agronomy increased smallholder fresh-fruit-bunch yields approximately 40% across 30 paired fields.",
        "Profits were 20% higher without increased labor requirements.",
        "Avoided deforestation was a proposed consequence, not a directly measured outcome."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "Indonesia increased smallholder replanting assistance to IDR60 million per hectare in 2024.",
        "Modeled recovery of early-replanting income losses took seven to eight years despite subsidies and certified seedlings.",
        "Access barriers included missing land certificates, state-forest locations and minimum group-area requirements."
      ],
      "relevance_score": 0.91,
      "source_type": "academic"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "RSPO certification was associated with a 33% reduction in deforestation in the evaluated Indonesian plantations.",
        "The study found no causal reduction in peatland forest loss or active-fire detections.",
        "Certified areas held less than 1% of remaining forest within Indonesian oil palm plantations by 2015."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "Commitment-linked industrial concessions generally complied with zero-deforestation sourcing expectations during 2018–2020.",
        "The analysis found no detectable additional deforestation reduction relative to comparison concessions.",
        "The linked dataset covered 2,644 concessions, 1,222 mills and 75 refineries."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "Surveys covered 1,541 smallholder households across 73 Sumatra villages.",
        "Independent smallholders received little zero-deforestation information, capacity building or price differentiation.",
        "Village deforestation rates did not differ significantly between commitment-linked and comparison sourcing areas."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "The Papua license-review framework consolidated information on 55 oil palm companies.",
        "Recommendations included revoking 33 expired licenses and requiring corrective measures for 22 other companies.",
        "The report proposed restoring Indigenous Papuan rights as a guide to post-revocation land-use decisions."
      ],
      "relevance_score": 0.93,
      "source_type": "ngo"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Presidential Regulation 16/2025 expands mandatory ISPO certification across cultivation, processing, downstream derivatives and palm bioenergy.",
        "Plantation principles include environmental management, labor responsibility, community empowerment and transparency.",
        "Smallholders receive a four-year transition and may obtain public or plantation-fund support for certification costs."
      ],
      "relevance_score": 0.96,
      "source_type": "government"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "EUDR covers palm oil and requires production without deforestation after December 31, 2020.",
        "Due diligence requires producer-country legal compliance and harvest-plot geolocation.",
        "Application dates are December 30, 2026 for large and medium companies and June 30, 2027 for most micro and small enterprises."
      ],
      "relevance_score": 0.9,
      "source_type": "government"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "Indonesia challenged EU and French palm oil and palm-biofuel measures in WTO case DS593.",
        "The panel recognized environmental objectives but found discriminatory administration and procedural transparency failures.",
        "Arbitration over proposed retaliation levels was suspended effective June 29, 2026, pending possible compliance proceedings."
      ],
      "relevance_score": 0.96,
      "source_type": "international_organization"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Indonesia's 2026/27 palm oil production was forecast at 45.2 million tonnes following drought in 2026.",
        "Domestic use was forecast at 25.3 million tonnes under continued B50 implementation.",
        "Exports were forecast to fall 20% to 20 million tonnes.",
        "India, Pakistan and China were expected to remain principal export destinations."
      ],
      "relevance_score": 0.94,
      "source_type": "government"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "Higher biodiesel penetration was associated with short-run output gains and reduced dependence on imported diesel.",
        "The analysis identified export opportunity costs when palm oil was diverted into biodiesel.",
        "Fiscal simulations generated subsidy-funding shortfalls under several price, export and blending scenarios."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "Australian government funding supported a palm-waste composting project in Indonesia.",
        "An East Kalimantan pilot was installed in March 2026, with its first batch beginning April 9.",
        "The project uses mill effluent and empty fruit bunches; emissions reductions were still being assessed rather than numerically verified."
      ],
      "relevance_score": 0.86,
      "source_type": "international_organization"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia palm oil importing countries deforestation footprints 2025 2026",
    "Indonesian oil palm peat fires transboundary smoke exposure attribution",
    "Indonesia palm oil export revenue distribution workers smallholders",
    "Indonesia EUDR compliance costs independent oil palm smallholders",
    "Indonesia palm oil sustainability policies competitor trade diversion"
  ]
}
```
