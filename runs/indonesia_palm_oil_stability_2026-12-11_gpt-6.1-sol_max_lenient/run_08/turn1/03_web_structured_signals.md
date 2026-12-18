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
      "reason": "Identified as Indonesia's largest foreign palm-oil market; also named among export destinations in the 2025 industry statistics."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ],
      "reason": "Named destination with growing Indonesian palm-oil exports in 2025."
    },
    {
      "country": "BGD",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ],
      "reason": "Named destination with growing Indonesian palm-oil exports in 2025."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ],
      "reason": "Named destination with growing Indonesian palm-oil exports in 2025."
    },
    {
      "country": "European Union",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ],
      "reason": "Named destination bloc for Indonesian palm-oil exports, which decreased in 2025.",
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
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ],
      "reason": "Named destination for Indonesian palm-oil exports, which decreased in 2025."
    }
  ],
  "spillover_systems": [
    {
      "country": "MYS",
      "kind": "proxy",
      "confidence": 0.85,
      "evidence": [
        "W5",
        "W23"
      ],
      "reason": "Major palm-oil co-producer alongside Indonesia. Historical supply figures and joint market modeling provide competitor context, not evidence of a measured Indonesian spillover."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Palm-oil exports to India, identified as Indonesia's largest foreign market; exports to India declined in 2025.",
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
      "description": "Palm-oil product exports to China, with growth reported for 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "BGD",
      "direction": "Indonesia → Bangladesh",
      "description": "Palm-oil product exports to Bangladesh, with growth reported for 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "PAK",
      "direction": "Indonesia → Pakistan",
      "description": "Palm-oil product exports to Pakistan, with growth reported for 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "European Union",
      "direction": "Indonesia → European Union",
      "description": "Palm-oil product exports to the European Union, with a decline reported for 2025.",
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
      "description": "Palm-oil product exports to the United States, with a decline reported for 2025.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W3"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "India is Indonesia's largest foreign palm-oil market in the analysis.",
        "Domestic demand accounted for 67% of assessed deforestation exposure in 2024.",
        "Corporate zero-deforestation commitments covered almost 93% of observed exports.",
        "Peat degradation generated nearly 85% of assessed sector emissions."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "A 10-percentage-point increase in district oil-palm land share corresponded to about 6 percentage points faster poverty reduction during 2002–2015.",
        "The same expansion corresponded to approximately 9% faster household expenditure growth.",
        "Economic gains coincided with deforestation, fires, health problems and conflict."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "Reported 2025 palm-product exports totaled 32.343 million tonnes and earned US$35.87 billion.",
        "Exports grew to China, Malaysia, Bangladesh and Pakistan.",
        "Exports fell to India, the European Union and the United States.",
        "Domestic palm-oil use for biodiesel reached 12.704 million tonnes in 2025."
      ],
      "relevance_score": 1.0,
      "source_type": "industry"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "Mapped Indonesian oil-palm area reached 16.24 million hectares by 2019.",
        "Approximately 32% of old-growth forest loss during 2001–2019 ultimately became oil-palm plantations.",
        "Lower palm-oil prices were associated with less industrial plantation expansion and forest loss."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Indonesia and Malaysia supplied 85% of global palm oil in the historical figures cited.",
        "Oil palm supplied about 35% of vegetable oil using less than 10% of oil-crop land.",
        "Oil-palm development affected at least 193 threatened species worldwide.",
        "Replacing palm oil with other vegetable oils can shift or increase environmental damage."
      ],
      "relevance_score": 0.9,
      "source_type": "international_organization"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "First-rotation biodiesel following forest conversion showed no greenhouse-gas savings in the assessed scenarios.",
        "Second-rotation business-as-usual biodiesel showed approximately 65% savings relative to fossil fuel.",
        "Longer rotations and earlier-yielding varieties could improve life-cycle emissions performance."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "GHGSat detected three methane plumes from Indonesian palm-oil mills.",
        "Fewer than 10% of Indonesian mills had biogas systems installed.",
        "Available satellites could not independently constrain total sectoral emissions."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "Indonesia's 2015 fires burned an estimated 2.6 million hectares.",
        "Estimated national losses were US$16.1 billion, equivalent to 1.9% of GDP.",
        "The estimate excluded substantial longer-term health consequences and regional or global damages.",
        "Not all fires were associated with clearing oil-palm land."
      ],
      "relevance_score": 0.88,
      "source_type": "international_organization"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "Six major Indonesian fire events during 2004–2015 caused estimated losses totaling US$93.9 billion.",
        "Restoring 2.49 million hectares of degraded peatland was estimated to cost US$3.2–7 billion.",
        "Counterfactual restoration before the 2015 fires could have reduced fine-particulate emissions 24% and prevented approximately 12,000 premature deaths."
      ],
      "relevance_score": 0.8,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "Kais watershed modeling linked plantation conversion to 21% more surface runoff and 16.9% greater sediment yield.",
        "Modeled total nitrogen and phosphorus increased 78% and 144%, respectively.",
        "Results characterize a West Papua watershed rather than national averages."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "Monitored mature Sumatran oil-palm plantations did not contribute to eutrophication under studied baseflow conditions.",
        "Soil properties influenced nitrogen and phosphorus losses.",
        "Organic fertilization reduced nutrient fluxes relative to mineral fertilizer use."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "A five-year Sumatran experiment established 52 tree islands within an industrial oil-palm landscape.",
        "Tree islands generally improved biodiversity and ecosystem functioning.",
        "Tree enrichment did not reduce oil-palm yield at landscape scale.",
        "Tree islands cannot substitute for protecting remaining forests."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "Improved agronomy was tested in 30 paired smallholder fields across five Indonesian provinces.",
        "Fresh fruit bunch yields increased approximately 40%, adding 1.2 tonnes of crude palm oil per hectare.",
        "Profits increased approximately 20% while labor requirements remained unchanged."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "Jambi panel surveys associated oil-palm cultivation with 7.5% higher calorie consumption.",
        "Associated gains included 31% higher school spending and 39% higher remittances used as a higher-education expenditure proxy.",
        "The authors caution against generalizing beyond commercially oriented Jambi farmers."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "Case studies in Bengkayang and Sarolangun documented Indigenous land and livelihood losses from plantation development.",
        "Consultation, compensation and promised livelihood benefits were inadequate in the investigated cases.",
        "Women faced distinctive burdens after losing forest resources.",
        "The findings are case-based rather than national prevalence estimates."
      ],
      "relevance_score": 0.98,
      "source_type": "ngo"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "Palm-oil workers faced chemical exposure, heavy lifting, insecure contracts and production quotas.",
        "Project interventions reached 23,551 workers across palm oil and fish processing combined, not palm oil alone.",
        "An East Kalimantan palm-oil example supported health-insurance enrollment and expanded clinic access."
      ],
      "relevance_score": 0.9,
      "source_type": "international_organization"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "RSPO certification was associated with a 33% reduction in deforestation in the analyzed Indonesian plantations.",
        "No causal effect was detected on peatland forest clearing or active fires.",
        "Certified plantations contained less than 1% of forests remaining within Indonesian plantation areas by 2015.",
        "Approximately 97% of forest loss in certified plantations preceded submission of certification intention letters."
      ],
      "relevance_score": 1.0,
      "source_type": "academic"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "Certification welfare outcomes depended on villages' prior livelihoods.",
        "Combined welfare declined approximately 11% in formerly subsistence-based communities relative to comparable uncertified villages.",
        "Overall welfare improved approximately 4% in market-oriented communities."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "Independent smallholders faced financial, capacity, legal and political barriers to certification.",
        "The research followed initiatives involving 1,280 smallholders and assessed a database of 6,261 farmers.",
        "The authors judged government involvement and implementation assistance necessary for independent growers to achieve certification."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Papua's license review validated permit status for 55 oil-palm companies.",
        "Government recommended revoking 33 expired licenses and required corrective action from 22 other companies.",
        "Overlapping authorizations meant revoking one permit might not halt operations.",
        "License revocation did not automatically restore Indigenous land rights."
      ],
      "relevance_score": 0.96,
      "source_type": "ngo"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "Presidential Regulation 16/2025 replaced Regulation 44/2020, effective March 19, 2025.",
        "Mandatory certification covers plantations, downstream industries and palm-based bioenergy.",
        "Obligations apply immediately to plantation companies, after four years to smallholders and after two years to downstream and bioenergy companies.",
        "Public and plantation-fund financing can support smallholder certification."
      ],
      "relevance_score": 0.99,
      "source_type": "government"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "EU Regulation 2023/1115 covers palm oil among multiple deforestation-risk commodities.",
        "Due diligence requires traceability to production plots using geographic coordinates.",
        "The overview lists application from December 30, 2026 for most operators and June 30, 2027 generally for micro and small operators."
      ],
      "relevance_score": 0.9,
      "source_type": "government"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "A dynamic palm-oil market model examines Indonesia and Malaysia over 1988–2016.",
        "A modeled 50% domestic production tax reduces cumulative carbon dioxide emissions by 7.4 gigatonnes.",
        "Coordinated import tariffs with credible commitment reduce modeled emissions by 5.4 gigatonnes.",
        "Uncoordinated or insufficiently sustained tariffs have weaker effects."
      ],
      "relevance_score": 0.97,
      "source_type": "academic"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "Indonesia challenged EU and French palm-oil and biofuel measures in WTO dispute DS593.",
        "The panel identified discriminatory administration and French tax-treatment violations while recognizing legitimate environmental objectives.",
        "The panel report was adopted on February 24, 2025.",
        "The July 21, 2026 update reported suspended retaliation arbitration pending potential compliance proceedings."
      ],
      "relevance_score": 0.97,
      "source_type": "international_organization"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "The URL identifies a PDF named Perpres Nomor 16 Tahun 2025."
      ],
      "relevance_score": 0.15,
      "source_type": "government"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia palm oil exports 2025 destination volumes by country",
    "Indonesian palm oil fires transboundary health impact attribution",
    "EU deforestation regulation Indonesian palm oil smallholder compliance costs",
    "Indonesia palm oil mill methane capture verified emission reductions",
    "Indonesia palm oil Indigenous land rights remedy outcomes"
  ]
}
```
