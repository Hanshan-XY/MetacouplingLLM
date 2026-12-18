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
        "W2"
      ],
      "reason": "Identified as the leading export market for Indonesian palm oil."
    },
    {
      "country": "PAK",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2"
      ],
      "reason": "Identified as an Indonesian palm oil export market that overtook China for second place."
    },
    {
      "country": "CHN",
      "kind": "direct",
      "confidence": 0.98,
      "evidence": [
        "W2"
      ],
      "reason": "Explicitly named as an Indonesian palm oil export destination."
    },
    {
      "country": "USA",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W5"
      ],
      "reason": "Prominent final-demand location in the 2000–2013 model of Indonesian palm oil and palm kernel oil supply chains; not current bilateral import evidence."
    },
    {
      "country": "JPN",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W5"
      ],
      "reason": "Prominent final-demand location in the 2000–2013 model of Indonesian palm oil and palm kernel oil supply chains; not current bilateral import evidence."
    }
  ],
  "spillover_systems": [
    {
      "country": "MYS",
      "kind": "proxy",
      "confidence": 0.8,
      "evidence": [
        "W11"
      ],
      "reason": "Producer-competition proxy: Indonesia and Malaysia together supplied about 85% of world palm oil in 2014; no Indonesia-caused spillover is established."
    }
  ],
  "flows": [
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "IND",
      "direction": "Indonesia → India",
      "description": "Palm oil exports from Indonesia to India, identified as the leading export market.",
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
      "description": "Palm oil exports from Indonesia to Pakistan, which overtook China as the second-largest export market.",
      "kind": "direct",
      "confidence": 0.99,
      "evidence": [
        "W2"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "CHN",
      "direction": "Indonesia → China",
      "description": "Palm oil exports from Indonesia to China, a destination named in the 2023–2024 supply-chain analysis.",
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
      "description": "Modelled Indonesian palm oil and palm kernel oil serving United States final demand during 2000–2013, including indirect supply chains rather than only direct shipments.",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W5"
      ]
    },
    {
      "category": "matter",
      "source_country": "IDN",
      "target_country": "JPN",
      "direction": "Indonesia → Japan",
      "description": "Modelled Indonesian palm oil and palm kernel oil serving Japanese final demand during 2000–2013, including indirect supply chains rather than only direct shipments.",
      "kind": "proxy",
      "confidence": 0.9,
      "evidence": [
        "W5"
      ]
    }
  ],
  "evidence_cards": [
    {
      "source_id": "W1",
      "claims_supported": [
        "Provides provincial Indonesian oil palm area and production statistics for 2025.",
        "Combines estate establishment survey data with smallholder statistics.",
        "Commodity trade information derives from customs export and import documentation."
      ],
      "relevance_score": 0.8,
      "source_type": "government"
    },
    {
      "source_id": "W2",
      "claims_supported": [
        "Indonesia produced approximately 47 million tonnes of palm oil in 2024, with 53% consumed domestically.",
        "India led export markets; Pakistan overtook China for second place.",
        "Domestic demand accounted for roughly two-thirds of model-allocated deforestation exposure, including historical clearing.",
        "Peat burning and subsidence represented almost 85% of assessed sectoral emissions."
      ],
      "relevance_score": 1.0,
      "source_type": "other"
    },
    {
      "source_id": "W3",
      "claims_supported": [
        "District-level analysis examines Indonesian palm oil expansion during 2002–2015.",
        "A ten-percentage-point increase in oil palm land was associated with six-percentage-point faster poverty reduction and 9% faster expenditure growth over the study period.",
        "Expenditure gains came mainly from higher returns to agricultural labour.",
        "The study also reports increased deforestation, fires, certain health problems and conflict."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W4",
      "claims_supported": [
        "Mapped Indonesian oil palm area doubled to 16.24 million hectares during 2001–2019.",
        "Oil palm ultimately occupied 3.09 million hectares of former primary forest.",
        "Same-year forest clearing and oil palm planting accounted for 2.85 million hectares of direct conversion.",
        "Lower palm oil prices were associated with less industrial plantation expansion and forest loss."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W5",
      "claims_supported": [
        "Traces Indonesian palm oil and palm kernel oil through international final-demand systems during 2000–2013.",
        "India, China, Western Europe, the United States and Japan feature prominently in consumption footprints.",
        "Foreign final consumption induced 86–88% of associated land-use footprints during 2000–2010.",
        "Indirect supply chains can make consumption footprints exceed recorded direct imports."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W6",
      "claims_supported": [
        "Rainforest conversion to oil palm in Sumatra caused average losses of 174 tonnes of carbon per hectare.",
        "Belowground pools contributed up to 21% of carbon losses across studied managed systems.",
        "Some organic matter pools continued declining more than a decade after conversion."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W7",
      "claims_supported": [
        "Field measurements were taken in North Selangor, Malaysia, not Indonesia.",
        "Sampling covered forest, drainage, newly planted palms and mature plantations.",
        "Carbon dioxide and nitrous oxide contributed approximately 60% and 40% of estimated warming impact.",
        "Regional calculations attributed 16.6–27.9% of combined Indonesian and Malaysian national emissions to peat swamp conversion under stated assumptions."
      ],
      "relevance_score": 0.74,
      "source_type": "academic"
    },
    {
      "source_id": "W8",
      "claims_supported": [
        "Indonesia's 2015 fire crisis caused estimated domestic damages and losses of US$16.1 billion, approximately 1.9% of GDP.",
        "Roughly 2.6 million hectares burned between June and October 2015.",
        "The assessment links fire-assisted cheap land acquisition to profitable oil palm conversion.",
        "Loss estimates exclude overseas damages and do not isolate palm production's contribution."
      ],
      "relevance_score": 0.87,
      "source_type": "international_organization"
    },
    {
      "source_id": "W9",
      "claims_supported": [
        "SWAT+ modelling examines oil palm conversion in Indonesia's Kais River watershed.",
        "Modelled surface runoff increased 21% and sediment yield 16.9% relative to baseline.",
        "Modelled mean annual total nitrogen increased 78% and total phosphorus 144%."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W10",
      "claims_supported": [
        "GHGSat detected three methane plumes from Indonesian palm oil mills.",
        "Airborne measurements detected two plumes at Colombian facilities.",
        "Pond reflectivity artifacts and incomplete coverage limit sector-wide emissions estimation."
      ],
      "relevance_score": 0.9,
      "source_type": "academic"
    },
    {
      "source_id": "W11",
      "claims_supported": [
        "Indonesia and Malaysia supplied about 85% of global palm oil in 2014.",
        "The brief identifies at least 193 threatened species affected by palm oil production.",
        "Oil palm produces approximately 35% of vegetable oil using less than 10% of oil-crop land.",
        "Replacing palm oil with other oils can displace environmental damage because alternatives require more land."
      ],
      "relevance_score": 0.94,
      "source_type": "international_organization"
    },
    {
      "source_id": "W12",
      "claims_supported": [
        "Estimated Indonesian yields represented 62% of attainable output on large plantations and 53% on smallholdings.",
        "A mixed intensification and targeted-expansion scenario projects avoiding 2.6 million hectares of forest and peat conversion.",
        "The scenario projects avoiding 732 million tonnes of carbon dioxide-equivalent emissions relative to historical trends.",
        "Projected benefits depend on implementation and excluding fragile ecosystems from expansion."
      ],
      "relevance_score": 0.96,
      "source_type": "academic"
    },
    {
      "source_id": "W13",
      "claims_supported": [
        "Jambi smallholders had an estimated average technical efficiency score of 0.59.",
        "A ten-percentage-point efficiency improvement was associated with about 8% more oil palm land expansion during 2012–2018.",
        "Most additional land was purchased and already agricultural.",
        "Estimated rebound could offset roughly half of theoretical land savings."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W14",
      "claims_supported": [
        "A five-year Sumatra experiment tested 52 tree islands within an oil palm landscape.",
        "Tree islands improved biodiversity and ecosystem multifunctionality.",
        "Plantation-scale palm oil yield was maintained despite reduced production inside tree islands."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W15",
      "claims_supported": [
        "A single-site Jambi trial found no significant cumulative yield differences among management treatments during 2017–2020.",
        "Mechanical weeding increased profit by approximately 12%.",
        "Reduced-input management supported greater understory plant richness and ecosystem multifunctionality."
      ],
      "relevance_score": 0.95,
      "source_type": "academic"
    },
    {
      "source_id": "W16",
      "claims_supported": [
        "The 2001–2015 evaluation estimated that RSPO certification reduced deforestation rates by 33%.",
        "By 2015, certified plantations contained less than 1% of forest remaining within Indonesian oil palm concessions.",
        "The study found no causal evidence of reduced peatland deforestation or active fire detections."
      ],
      "relevance_score": 0.99,
      "source_type": "academic"
    },
    {
      "source_id": "W17",
      "claims_supported": [
        "The analysis covered 36,311 Indonesian villages during 2000–2018.",
        "Certification was associated with poverty reduction in previously market-integrated communities.",
        "Comparable poverty benefits were not found where earlier subsistence livelihoods dominated."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W18",
      "claims_supported": [
        "Independent farmers produced about one-third of regional output but supplied only 7% of certified mills' fruit.",
        "Only 36% of certified mills had ever purchased from independent farmers.",
        "Uneven participation largely reflected geography and historical sourcing rather than demonstrated post-certification expulsion."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W19",
      "claims_supported": [
        "The study surveyed 1,541 farm households in 73 Sumatran villages.",
        "Independent farmers received little commitment-specific training or differentiated pricing.",
        "Traceability remained limited through intermediaries.",
        "Committed-buyer villages had low deforestation rates similar to comparison villages."
      ],
      "relevance_score": 0.98,
      "source_type": "academic"
    },
    {
      "source_id": "W20",
      "claims_supported": [
        "Indonesia's replanting subsidy doubled from 30 million to 60 million rupiah per hectare in 2024.",
        "By 2023, 326,308 hectares had been approved against a 2.5-million-hectare goal.",
        "Modelled subsidized replanting at age 25 could increase long-term profitability by 30%, with income recovery taking seven or eight years.",
        "Land documentation and farmer-group requirements create administrative eligibility barriers."
      ],
      "relevance_score": 0.94,
      "source_type": "academic"
    },
    {
      "source_id": "W21",
      "claims_supported": [
        "The investigation examined PT Sintang Raya operations in three West Kalimantan villages.",
        "Residents reported inadequate consultation, compensation and remedies.",
        "Reported harms included lost farmland, poorer water quality and salinization associated with plantation drainage.",
        "The report documented police harassment, intimidation and prosecution of plantation opponents."
      ],
      "relevance_score": 0.96,
      "source_type": "ngo"
    },
    {
      "source_id": "W22",
      "claims_supported": [
        "The U.S. Department of Labor lists Indonesian palm fruit as produced with child and forced labour.",
        "Input-linked risks extend to Indonesian palm oils, palm kernel oils and oleochemicals.",
        "The classification does not establish exploitation in every Indonesian palm product or export shipment."
      ],
      "relevance_score": 0.95,
      "source_type": "government"
    },
    {
      "source_id": "W23",
      "claims_supported": [
        "Higher-blend biodiesel scenarios project foregone crude palm oil export earnings exceeding fossil diesel import savings.",
        "More ambitious blending scenarios project lower real GDP and household consumption and wider current-account deficits.",
        "Additional feedstock demand could drive forest or peat conversion that undermines emissions savings."
      ],
      "relevance_score": 0.95,
      "source_type": "government"
    },
    {
      "source_id": "W24",
      "claims_supported": [
        "EU regulation covers palm oil and requires plot-level traceability and company due diligence.",
        "Scheduled application dates are December 30, 2026 for larger operators and June 30, 2027 for micro and small operators.",
        "Palm oil accounted for approximately 35% of deforestation associated with EU consumption during 2008–2017; this is not Indonesia-specific."
      ],
      "relevance_score": 0.83,
      "source_type": "government"
    },
    {
      "source_id": "W25",
      "claims_supported": [
        "Indonesia initiated WTO dispute DS593 against EU palm-based biofuel measures on December 9, 2019.",
        "The panel report was adopted on February 24, 2025.",
        "The panel accepted legitimate environmental objectives but found discriminatory administration and procedural shortcomings.",
        "Indonesia requested suspension of trade concessions in March 2026 over alleged EU non-compliance."
      ],
      "relevance_score": 0.94,
      "source_type": "international_organization"
    }
  ],
  "suggested_followup_queries": [
    "Indonesia palm oil exports European Union destinations 2025",
    "Indonesia palm oil direct exports United States Japan 2025",
    "Indonesia palm oil transboundary haze affected countries attribution",
    "Indonesia palm oil export revenues by importing country 2025",
    "Indonesia Malaysia palm oil competition trade diversion sustainability"
  ]
}
```
