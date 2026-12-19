export const meta = {
  name: 'nt4-judgment',
  description: 'Adversarial judgment pass over the 1 nt4 water-only research verdict',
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
const ITEMS = [{"id": "AUT008<->LIE011", "kind": "census", "name_a": "Vorarlberg", "name_b": "Vaduz", "iso_a": "AUT", "iso_b": "LIE", "arc_km": "", "gap_m": "492", "corridor_union": "0.21", "ne_river_f2500": "", "ne_lake_f125": "0.00", "hydro_river_f500": "0.21", "hydro_lake_f500": "0.00", "expect_lake": false, "research": {"water_only": false, "water_type": "river", "water_body": "No shared water body; the nearby Alpine Rhine separates Vaduz from Sevelen and Buchs, Switzerland", "has_fixed_crossing": "no", "barrier": false, "confidence": "high", "reason": "Liechtenstein's official municipal-boundary layer and the Historical Lexicon show that Vaduz borders Schaan, Triesenberg, Triesen and, across the Alpine Rhine, the Swiss municipalities Buchs and Sevelen—not Austria. Vorarlberg's Liechtenstein line is instead held by municipalities including Planken and Schaan, so the 492 m gap is intervening-unit/diagonal non-adjacency, not a defined Vorarlberg–Vaduz water line. The Rhine road bridge connects Vaduz with Sevelen, Switzerland; no fixed crossing directly links Vaduz and Vorarlberg. `river` denotes the nearby Rhine only because the schema has no `none` type."}}]
const NO_REPO = "EVIDENCE RULE: judge ONLY from (a) the research verdict quoted below, (b) the deterministic geometric context given here, and (c) your own geographic knowledge. Do NOT read files from the repository, do NOT search for or consult any prior audit record, ledger, verdict file, or shipped data for this pair -- this pass must be independent of every earlier adjudication. If you find yourself wanting to open a file, don't; reason from the evidence in front of you and say what you could not verify."
const REMINDER = "RULE REMINDER -- water_only asks whether the shared border is ENTIRELY WATER; the number of named water features is irrelevant. Only NON-WATER counts against it: dry land, a watershed/ridge line, a surveyed straight line, an overland connector or portage. The ACCEPTANCE STANDARD IS MATERIALITY: a genuine land corridor of that kind defeats water_only REGARDLESS of its share of the arc, while digitization noise (buffer undercount on a wide river, sub-km offsets) does not; the '~20%' figure the research pass may cite is only a screening tolerance. Therefore you MUST name any dry component you can identify -- what it is, roughly where, and its approximate length -- in `reason`, or state explicitly that you can identify none. The deterministic screen shares given below are geodesic coverages of the WB geometry and are evidence about the dry share, not a verdict."
const LAKE_TESTS = "LAKE-SPECIFIC TESTS (the failure modes this pass exists to catch):\n  (L1) DEFINED-LINE TEST: is there a defined boundary line in the water separating exactly THESE TWO units, with their facing shores meeting along it? If they meet only at a POINT or CORNER (e.g. a mid-lake tripoint/quadripoint), that is NOT a shared border -> water_only=false, reason 'corner/point contact'.\n  (L2) DIAGONAL NON-ADJACENCY: verify the median line facing this pair does not actually belong to a DIFFERENT pair of units. Name the units on each side.\n  (L3) An UNDEFINED or actively disputed boundary line in the water (e.g. no agreed delimitation) is a genuine reason for water_only=false -- but say explicitly that the objection is 'undefined line', not 'not water'."
const CENSUS_FRAME = "NON-TOUCHING PAIR: the two polygons do not touch in the source geometry. Some genuine water borders are digitized that way (each unit drawn to its own shore), but many non-touching pairs are simply NOT adjacent -- especially across large lakes, where the water between two units belongs to a DIFFERENT pair (diagonal non-adjacency). The research pass had to show a DEFINED line in the water between exactly these two units; test that claim hard."
function geo(p) {
  if (p.kind === 'census') {
    return 'The two polygons do NOT touch: nearest gap ' + p.gap_m + ' m; the straight corridor between them lies ' +
      p.corridor_union + ' within mapped water (lake share ' + (p.hydro_lake_f500 || '0') + ', river share ' + (p.hydro_river_f500 || '0') + ').'
  }
  const bits = []
  if (p.ne_river_f2500) bits.push('NE-river share@2.5km ' + p.ne_river_f2500)
  if (p.ne_lake_f125) bits.push('NE-lake share@125m ' + p.ne_lake_f125)
  if (p.hydro_river_f500) bits.push('HydroRIVERS@500m ' + p.hydro_river_f500)
  if (p.hydro_lake_f500) bits.push('HydroLAKES@500m ' + p.hydro_lake_f500)
  return 'Shared-border arc: ' + p.arc_km + ' km. Deterministic screen shares: ' + (bits.length ? bits.join('; ') : 'none recorded') + '.'
}
phase('Judge')
const out = await parallel(ITEMS.map(p => () =>
  agent(
    'You are the independent ADVERSARIAL JUDGMENT pass (2 of 2) of a two-pass audit of a ' +
    'candidate water-only border classification in a subnational adjacency database (World ' +
    'Bank Official Boundaries). A separate research pass (different vendor, with web access) ' +
    'returned the verdict below. Your job is to try to REFUTE it using its own cited ' +
    'reasoning and your geographic knowledge. You have no web access -- judge the evidence.\n\n' +
    NO_REPO + '\n\n' +
    'Pair: ' + p.name_a + ' (' + p.iso_a + ') <-> ' + p.name_b + ' (' + p.iso_b + '), id ' + p.id + '.\n' +
    geo(p) + '\n' +
    'This pair does NOT currently ship as water-only.\n\n' +
    (p.kind === 'census' ? CENSUS_FRAME + '\n\n' : '') +
    'RESEARCH VERDICT: ' + JSON.stringify(p.research) + '\n\n' +
    REMINDER + '\n\n' +
    ((p.expect_lake || p.kind === 'census') ? LAKE_TESTS + '\n\n' : '') +
    'Also decide water_type independently: river | lake | reservoir-on-river | lagoon. A type ' +
    'change alone does not change water_only.\n' +
    'Set objection to the SINGLE best reason if water_only=false: dry-land | undefined-line | ' +
    'not-adjacent | multi-feature-only | other. Use none when water_only=true. Never use ' +
    'multi-feature-only as grounds for false.\n' +
    'Set dry_component to the named dry/non-water component with its approximate length, or ' +
    '"none identified".\n' +
    'Set needs_human=true if (a) your verdict is water_only=true, or (b) your confidence is ' +
    'low, or (c) your water_only disagrees with the research pass. None of these pairs ' +
    'currently ships as water-only, so a true verdict would change shipped data and gets ' +
    'maintainer review.\n' +
    'Return your own independent verdict.',
    { label: 'judge:' + p.id, model: 'sonnet', schema: VERDICT }
  ).then(v => ({ id: p.id, judge: v }))
))
return out.filter(Boolean)
