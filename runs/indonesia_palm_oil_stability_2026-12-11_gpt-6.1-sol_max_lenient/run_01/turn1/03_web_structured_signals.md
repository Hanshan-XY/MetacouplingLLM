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
      "reason": "India was the largest export destination in Trase's analysis; official statistics also document Indonesian crude palm oil shipments there in 2024."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W1"
      ],
      "reason": "Named as an Indonesian palm oil destination, overtaking China in the destination ranking."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W1"
      ],
      "reason": "Explicitly identified as a destination for Indonesian palm oil exports."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W1"
      ],
      "reason": "An identified export destination; Indonesian palm oil exports to the bloc roughly halved during 2018–2024.",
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
      "confidence": 0.94,
      "evidence": [
        "W3"
      ],
      "reason": "Industry reporting identifies declining 2025 shipments to the United States within a broader palm-product export aggregate."
    },
    {
      "country": "CHE",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W23"
      ],
      "reason": "Received 21 tonnes under sustainability-linked Indonesian palm-product preferences in 2022; none entered under those preferences in 2023–2024."
    }
  ],
  "spillover_systems": [],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Indonesia exported 2.62 million tonnes of crude palm oil to India in 2024.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "PAK",
      "direction": "Indonesia → Pakistan",
      "description": "Palm oil exports from Indonesia to Pakistan are identified in the 2023–2024 supply-chain analysis.",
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
      "description": "Palm oil exports from Indonesia to China are identified in the supply-chain analysis.",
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
      "description": "Indonesian palm oil exports to the European Union roughly halved between 2018 and 2024.",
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
      "target_country": "USA",
      "direction": "Indonesia → United States",
      "description": "Indonesian palm-product exports to the United States declined in 2025; the reporting covers a broader product aggregate than palm oil alone.",
      "kind": "proxy",
      "confidence": 0.94,
      "evidence": [
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHE",
      "direction": "Indonesia → Switzerland",
      "description": "Switzerland received 21 tonnes of Indonesian palm products under sustainability-linked preferences in 2022; no imports used those preferences in 2023–2024.",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W23"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "Domestic consumption was linked to 67% of the assessed deforestation footprint.",
        "India was the largest export destination, while Pakistan overtook China.",
        "Exports to the European Union roughly halved between 2018 and 2024.",
        "Peat subsidence released nearly 148 million tonnes of carbon dioxide equivalent in 2024."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "Indonesia produced 45.44 million tonnes of palm oil in 2024.",
        "2024 palm oil exports totaled 22.98 million tonnes, worth US$21.62 billion.",
        "India received 2.62 million tonnes of Indonesian crude palm oil in 2024.",
        "Smallholders accounted for 37.35% of national palm oil production."
      ],
      "relevance_score": 0.96,
      "source_type": "government"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "Broad palm-product exports reached 32.343 million tonnes and US$35.87 billion in 2025.",
        "Biodiesel feedstock use reached 12.704 million tonnes in 2025.",
        "Palm-product exports expanded to China, Malaysia, Bangladesh and Pakistan.",
        "Palm-product exports declined to India, the European Union and the United States."
      ],
      "relevance_score": 0.94,
      "source_type": "industry"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "During 2002–2015, ten percentage points more oil-palm land corresponded to about six percentage points faster district poverty reduction.",
        "The same expansion corresponded to roughly 9% faster household expenditure growth.",
        "Expansion was also associated with deforestation, fires, respiratory problems, malaria and social conflict."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Oil palm occupied approximately 7.8 million hectares of formerly forested Indonesian land by 2020.",
        "Approximately 8.8 million cleared hectares remained unused in 2020.",
        "44% of deforested land lacked detectable productive use for at least five years."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Flux-informed lifecycle accounting produced approximately 20% higher emissions than conventional accounting.",
        "Under evaluated conditions, first-rotation biodiesel from forest-converted plantations showed no modeled greenhouse-gas savings over fossil diesel.",
        "Second-rotation plantations or already degraded land could potentially deliver substantial emission savings."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "The global comparison identifies palm oil as having the highest oil yield per cultivated area.",
        "Tropical forest conversion increases palm oil's greenhouse-gas emissions.",
        "IUCN recommends avoiding natural-ecosystem conversion and improving production on existing farmland."
      ],
      "relevance_score": 0.74,
      "source_type": "international_organization"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "The Aceh study compiled 2,029 reported flood events during 2011–2018.",
        "Reported flooding was associated with lower tree cover, greater oil palm coverage and higher precipitation.",
        "Areas with higher poverty rates were more susceptible to reported flooding."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "Kais watershed modeling estimated 21% greater surface runoff after oil-palm establishment.",
        "Modeled sediment yields increased 16.9% relative to baseline conditions.",
        "Modeled annual total nitrogen and phosphorus increased 78% and 144%, respectively."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "A five-year Sumatra experiment tested 52 tree islands within an oil palm plantation.",
        "Tree islands increased biodiversity and ecosystem functioning relative to conventional monocultures.",
        "No statistically significant reduction in overall landscape-scale production was detected."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "Higher oil-palm yields increased agricultural rents across all modeled scenarios.",
        "Land sparing emerged only with highly inelastic demand and extremely low crop prices.",
        "The authors recommend pairing productivity improvements with spatial planning and enforcement against further conversion."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "Plantation comparisons for 2001–2015 estimated a 33% reduction in deforestation rates from certification.",
        "No causal reduction in peatland forest loss or active fire detections was found.",
        "Certified properties held less than 1% of forests remaining inside Indonesian oil palm plantations in 2015."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "Certification was associated with poverty reduction in market-oriented but not subsistence-based communities.",
        "Matched comparisons found about an 11% decline in combined well-being indicators in previously subsistence-based communities.",
        "Market-oriented communities experienced roughly 4% improvement in combined well-being indicators."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "The perspective cites corporate control of roughly 60% of Indonesia's planted oil-palm area.",
        "Cited 2001–2019 estimates attribute 75% of immediate forest-to-oil-palm conversion to corporations.",
        "Independent growers face barriers involving tenure, credit, quality seedlings and certification."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "The Sumatra study surveyed 1,541 farm households across 73 villages.",
        "77% of surveyed producers relied on intermediaries rather than selling directly to mills.",
        "Independent growers encountered weak communication and negligible price differentiation from committed supply chains.",
        "Deforestation in committed companies' sourcing areas was low but similar to patterns elsewhere."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "Modeled B50–B70 scenarios lost more crude palm oil export earnings than they saved through reduced diesel imports.",
        "Higher-blend scenarios reduced modeled real GDP and household consumption.",
        "Additional feedstock demand could increase forest and peat conversion risks."
      ],
      "relevance_score": 0.95,
      "source_type": "government"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "USDA forecast Indonesian biodiesel consumption of 17.5 billion litres in 2026.",
        "Palm oil export levies finance subsidies for mandatory domestic biodiesel blending.",
        "USDA expected Indonesian biodiesel exports to be virtually zero in 2026."
      ],
      "relevance_score": 0.92,
      "source_type": "government"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "The Papua licence review validated the legal status of 55 oil palm companies.",
        "Government recommendations included revoking 33 expired licences and corrective action for 22 other companies.",
        "Overlapping authorizations can allow operations to continue after one permit is revoked."
      ],
      "relevance_score": 0.92,
      "source_type": "ngo"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "HRW investigated PT Sintang Raya's oil palm operations in three West Kalimantan villages.",
        "Residents reported inadequate consultation, compensation and police intimidation.",
        "The report links peat clearing and drainage with carbon release and damage to local livelihoods."
      ],
      "relevance_score": 0.96,
      "source_type": "ngo"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "A union representative reported casual employment, low wages and weak protection among women plantation workers.",
        "Women handling fertilization chemicals reportedly lacked adequate protective equipment and routine health checks.",
        "GAPKI reported preparing plantation guidelines supporting sustainable palm oil."
      ],
      "relevance_score": 0.86,
      "source_type": "international_organization"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "The 2016 investigation interviewed 120 workers at five Indonesian Wilmar-linked plantation companies.",
        "Amnesty documented hazardous child labour and discriminatory treatment of women.",
        "Three of the five investigated growers held sustainability certification.",
        "Export records and company disclosures linked the investigated supply chains to nine global companies."
      ],
      "relevance_score": 0.95,
      "source_type": "ngo"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "Indonesia's 2015 fire crisis caused at least US$16.1 billion in estimated damage and losses.",
        "Agriculture, mainly oil palm, contributed about half of Central Kalimantan's assessed losses.",
        "The multi-sector assessment excluded regional, global and long-term health damages."
      ],
      "relevance_score": 0.78,
      "source_type": "international_organization"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Switzerland received 21 tonnes of Indonesian palm products under sustainability-linked preferences in 2022.",
        "No imports used those Swiss preferences in 2023–2024.",
        "Norway and Iceland recorded no imports under their conditional preferences through 2024.",
        "Swiss preferential access relies on recognized third-party sustainability certification."
      ],
      "relevance_score": 0.97,
      "source_type": "international_organization"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "The WTO adopted the DS593 panel report on 24 February 2025.",
        "The panel identified discriminatory EU administration involving delayed data review and low-risk certification criteria.",
        "Indonesia did not establish that key EU restrictions were more trade-restrictive than necessary."
      ],
      "relevance_score": 0.93,
      "source_type": "international_organization"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "The EU deforestation-free products regulation covers palm oil and requires production-plot traceability.",
        "General application is scheduled for 30 December 2026, with micro and small operators following on 30 June 2027.",
        "Commission estimates attribute 35% of covered EU-linked deforestation during 2008–2017 to palm oil."
      ],
      "relevance_score": 0.81,
      "source_type": "government"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia palm oil exports China Pakistan deforestation footprints",
    "Indonesia oil palm fires transboundary haze source attribution",
    "Indonesia palm oil smallholder costs EU deforestation regulation",
    "Indonesia palm oil women workers wages 2026 survey"
  ]
}
```
