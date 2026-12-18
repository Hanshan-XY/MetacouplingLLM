export const meta = {
  name: 'ua1-web2-judgment-canary',
  description: 'Adversarial judgment pass, web allowed, over 1 water-screen research verdicts',
  phases: [{ title: 'Judge' }],
}
const VERDICT = {
  type: 'object',
  properties: {
    water_only: { type: 'boolean' },
    water_type: { enum: ['river', 'lake', 'reservoir-on-river', 'lagoon'] },
    water_body: { type: 'string' },
    has_fixed_crossing: { enum: ['yes', 'no', 'unknown'] },
    objection: { enum: ['none', 'dry-land', 'undefined-line', 'not-adjacent', 'multi-feature-only', 'other'] },
    dry_component: { type: 'string' },
    confidence: { enum: ['high', 'medium', 'low'] },
    needs_human: { type: 'boolean' },
    reason: { type: 'string' },
  },
  required: ['water_only', 'water_type', 'water_body', 'has_fixed_crossing', 'objection', 'dry_component', 'confidence', 'needs_human', 'reason'],
  additionalProperties: false,
}
const ITEMS = [{"id": "ALB011<->ALB017", "name_a": "Has", "name_b": "Kukes", "iso": "ALB", "country": "Albania", "border_km": "42.9", "geom_text": "Shared border: the two units' outlines coincide for 42.9 km.", "nomination": "This pair was nominated by the deterministic screen because at least half of the border lies within a few kilometres of a named Natural Earth river centerline; and at least half of the border lies within 500 m of a HydroRIVERS reach of 10 m3/s or more; and at least 40% of the border lies within 500 m of a HydroLAKES polygon.", "hr_all": "0.89", "hr_ge10": "0.82", "hr_ge100": "0.44", "dis_max": "194.92", "dis_med": "66.33", "hl_500": "1.00", "hl_names": "Fierza Reservoir (39.3 km2)", "ne_river_2500": "0.66", "ne_river_min_km": "0.0", "ne_lake_125": "0.00", "lake_in_play": true, "research": {"water_only": true, "water_type": "lake", "water_body": "Fierza Reservoir", "has_fixed_crossing": null, "barrier": true, "confidence": "high", "reason": "The UN Albania map labels Lake Fierza with district boundaries, and Natural Earth shows the Drin centerline through it. World Bank and HydroLAKES keep the entire Has-Kukes boundary on the broad reservoir, which requires bridge or boat crossing."}}]
const NO_REPO = "EVIDENCE RULE: judge ONLY from (a) the research verdict quoted below, (b) the deterministic geometric context given here, (c) your own geographic knowledge, and (d) public web sources you find and read yourself (the sources the research cites, official boundary descriptions and maps, gazetteers, encyclopedias). Do NOT read files from the repository or anywhere else on this computer, do NOT search for or consult any prior audit record, ledger, verdict file, or shipped data for this pair, nor the data, code or documentation of any database, dataset or software package that lists or classifies administrative adjacencies or water borders, wherever it is published (GitHub, PyPI, Zenodo or elsewhere) -- this pass must be independent of every earlier adjudication. If a search result is such a record, do not open it. If you find yourself wanting to open a file, don't. Name in reason the web sources you relied on, and say what you could not verify."
const REMINDER = "RULE REMINDER -- water_only asks whether the shared border is ENTIRELY WATER; the number of named water features is irrelevant, and so is the size of the watercourse: a brook, wadi, drain or canal is water. Only NON-WATER counts against it: dry land, a watershed/ridge line, a surveyed straight line, a road or cadastral line, an overland connector. The ACCEPTANCE STANDARD IS MATERIALITY: a genuine dry segment of that kind defeats water_only REGARDLESS of its share of the border, while digitization noise (sub-km offsets between the border line and the stream) does not; the '~20%' figure the research pass may cite is only a screening tolerance. Therefore you MUST name any dry component you can identify -- what it is, roughly where, and its approximate length -- in `reason`, or state explicitly that you can identify none. A research 'true' whose own reason concedes a dry stretch (\"follows the river for most of its length\", \"then runs along the ridge\", \"except for a short overland section\") is refuted by its own evidence unless that stretch is digitization noise. The deterministic screen shares given below are geodesic coverages of the World Bank border geometry and are evidence about water presence, not a verdict."
const CREEK_TESTS = "CREEK TESTS (the failure modes this pass exists to catch, in BOTH directions -- a wrong 'false' must be overturned too):\n  (C1) PARTIAL FOLLOWING: small streams very often define only a stretch of an administrative border, which then leaves the stream for a watershed, road, cadastral line or ridge. The whole-border test applies to the FULL border length given below. A HydroRIVERS share well under 1.00 on a border of tens of kilometres usually means kilometres of non-water border; ask what the rest is.\n  (C2) NEARBY, NOT ON: a stream running parallel to the border within a few hundred metres, or crossing it, gives the same screen signal as a stream that IS the border. Decide from the boundary's geography whether the line follows the watercourse.\n  (C3) HEADWATERS: a border that follows a stream to its source and continues overland along the divide is NOT water-only unless the overland part is negligible digitization noise.\n  (C4) WADIS AND DRAINS: seasonal wadis, drainage ditches and canals ARE watercourses (type 'river'); a dry valley with no defined channel is dry land. Do not refute a 'true' merely because the stream is small, seasonal or wadeable -- that is the barrier question, not the water_only question.\n  (C5) MARINE WATER: if the water between the units is a harbour, sea strait, bay or tidal inlet open to the sea rather than an inland watercourse or lake, say so in water_body, type it 'lagoon', and set needs_human=true whatever your verdict -- the database's shipped water-only class so far holds rivers and lakes only, and a marine border is a maintainer ruling."
const LAKE_TESTS = "LAKE TESTS (a lake or reservoir is in play for this pair):\n  (L1) DEFINED-LINE TEST: where the border runs through the lake, is there a defined boundary line in the water separating exactly THESE TWO units, their facing shores meeting along it and not at a point or corner?\n  (L2) SHORE-TO-STREAM CONTINUITY: a border that runs along a stream to a lake shore and then along the shore (land) before re-entering water has a dry shore segment; name it.\n  (L3) An UNDEFINED or disputed line in the water is a genuine reason for water_only=false -- say the objection is 'undefined line', not 'not water'."
const EDGE_FRAME = "EXISTING EDGE NOMINATED BY THE WATER SCREENS: the two polygons touch along the border described below (along part of some borders they face each other across a narrow channel or strip, or overlap, and that part belongs to the border too), and a deterministic screen nominated it because a large share of the border lies close to a river or lake feature in Natural Earth, HydroRIVERS or HydroLAKES (the reason is given for each pair)."
function geo(p) {
  let s = p.geom_text + ' Deterministic screen context (share of the border within geodesic 500 m): ' +
    'HydroRIVERS any reach ' + p.hr_all + ', reaches >= 10 m3/s ' + p.hr_ge10 + ', reaches >= 100 m3/s ' + p.hr_ge100 + '; HydroLAKES ' + p.hl_500 +
    ' (' + p.hl_names + ').'
  if (p.dis_max) s += ' The reaches within 500 m carry a mean annual discharge of at most ' + p.dis_max + ' m3/s (median ' + p.dis_med + ').'
  s += ' Natural Earth named-river share at 2.5 km ' + p.ne_river_2500 + (p.ne_river_min_km ? ' (nearest named river ' + p.ne_river_min_km + ' km away)' : ' (none within reach)') +
    '; Natural Earth lake share at 125 m ' + p.ne_lake_125 + '.'
  return s
}
phase('Judge')
const out = await parallel(ITEMS.map(p => () =>
  agent(
    'You are the independent ADVERSARIAL JUDGMENT pass (2 of 2) of a two-pass audit of a ' +
    'candidate water-only border classification in a subnational adjacency database (World ' +
    'Bank Official Boundaries). A separate research pass (different vendor, with web access) ' +
    'returned the verdict below. Your job is to try to REFUTE it using its own cited ' +
    'reasoning, your geographic knowledge and the web. You have web access: before you decide, check the sources ' +
    'the research cites, and any others you need on the course of this border (the WebSearch and WebFetch tools; if ' +
    'they are deferred, load them with ToolSearch first).\n\n' +
    NO_REPO + '\n\n' +
    'Pair: ' + p.name_a + ' <-> ' + p.name_b + ' (' + p.iso + ', ' + p.country + '), id ' + p.id + '.\n' +
    geo(p) + '\n' +
    'Why the screen nominated it: ' + p.nomination + '\n' +
    'This pair IS an edge of the graph: the two units share the border described above.\n\n' +
    EDGE_FRAME + '\n\n' +
    'RESEARCH VERDICT: ' + JSON.stringify(p.research) + '\n\n' +
    REMINDER + '\n\n' + CREEK_TESTS + '\n\n' +
    (p.lake_in_play ? LAKE_TESTS + '\n\n' : '') +
    'Also decide water_type independently: river | lake | reservoir-on-river | lagoon (a creek, brook, wadi or canal is river). ' +
    'A type change alone does not change water_only.\n' +
    'Decide has_fixed_crossing independently: yes | no | unknown -- a public road or rail bridge, causeway, culverted road or ' +
    'dam-top road lying in both units; on a small stream a road bridge or culvert counts.\n' +
    'Set objection to the SINGLE best reason if water_only=false: dry-land | undefined-line | ' +
    'not-adjacent | multi-feature-only | other. Use none when water_only=true. Never use ' +
    'multi-feature-only as grounds for false.\n' +
    'Set dry_component to the named dry/non-water component with its approximate length, or ' +
    '"none identified".\n' +
    'Set needs_human=true if (a) your confidence is low, or (b) your water_only disagrees with the research pass, or ' +
    '(c) the water is marine (C5), or (d) a maintainer map check is needed for another reason you state in reason. A ' +
    'water_only=true verdict does not by itself need it.\n' +
    'Return your own independent verdict.',
    { label: 'judge:' + p.id, model: 'claude-sonnet-5', schema: VERDICT, agentType: 'water-judge' }
  ).then(v => ({ id: p.id, judge: v }))
))
return out.filter(Boolean)
