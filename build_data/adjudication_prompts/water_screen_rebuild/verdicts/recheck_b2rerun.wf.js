export const meta = {
  name: 'bridge-recheck-b2rerun',
  description: 'Adversarial recheck of OSM-vs-agent has_bridge disagreements',
  phases: [ { title: 'Recheck' } ],
}
const SCHEMA = { type:'object', additionalProperties:false,
  required:['has_bridge','crossing','which_layer_was_wrong','confidence','evidence'],
  properties:{
    has_bridge:{type:'boolean'},
    crossing:{type:'string'},
    which_layer_was_wrong:{type:'string', enum:['osm','agent','both-partially']},
    confidence:{type:'string', enum:['low','medium','high']},
    evidence:{type:'string'} } }
function prompt(d) {
  return 'ADVERSARIAL RECHECK: two independent bridge classifications DISAGREE for the water border ' +
    d.name + '. Resolve the conflict with specific, citable evidence.\n' +
    'Layer 1 (deterministic OSM Overpass screen, bridge-tagged ways intersecting both units): has_bridge=' +
    d.osm + ', crossings found: ' + JSON.stringify(d.osm_crossings) + '\n' +
    'Layer 2 (web-research agent): has_bridge=' + d.agent + ', crossing: ' + JSON.stringify(d.agent_crossing) +
    ' (confidence ' + d.agent_conf + ')\n' +
    'RULES: a fixed crossing = road/rail BRIDGE, CAUSEWAY, DAM-TOP ROAD, or TUNNEL landing in BOTH units; ' +
    'ferries, boardwalks, low-water fords, and footbridge-scale structures do NOT count; structurally complete ' +
    'but politically closed counts; under-construction does not. Known failure modes to test: (a) OSM counts an ' +
    'unnamed local way / boardwalk / low_water_crossing near the border that is not a real vehicular crossing ' +
    'between THESE two units; (b) OSM misses a real named bridge because the tagged way does not geometrically ' +
    'intersect both unit polygons; (c) the agent cited a bridge that actually lands in a DIFFERENT unit pair. ' +
    'Verify the specific named crossing (or its absence) and where each end lands. Cite sources.'
}
const ITEMS = [{"pair": "SLE002<->SLE004", "name": "North West (SLE) <-> Southern (SLE), river: Ribbi River", "osm": "False", "osm_crossings": "", "agent": "True", "agent_crossing": "Mabang Bridge (officially renamed \"PC Ella Koblo Gulama Bridge\") — a dual-carriageway road bridge over the Ribbi River on the Songo–Moyamba highway, landing at Koya Chiefdom, Port Loko District (North", "agent_conf": "high"}, {"pair": "UGA051<->UGA064", "name": "Kibaale (UGA) <-> Kyenjojo (UGA), river: Muzizi River / wetland", "osm": "True", "osm_crossings": "yes", "agent": "False", "agent_crossing": "", "agent_conf": "medium"}, {"pair": "UGA062<->UGA074", "name": "Kyankwanzi (UGA) <-> Masindi (UGA), river: Kafu River", "osm": "False", "osm_crossings": "", "agent": "True", "agent_crossing": "Rwensororo Bridge (also referenced via the \"Masindi–Rwensororo road\"), a road bridge over the Kafu River connecting the Bwijanga/Rwensororo area of Masindi District (Bujenje County) to Kyankwanzi Dist", "agent_conf": "medium"}, {"pair": "UGA074<->UGA086", "name": "Masindi (UGA) <-> Nakaseke (UGA), river: Kafu River", "osm": "False", "osm_crossings": "", "agent": "True", "agent_crossing": "Ngoma–Bulyamushenyu Bridge — a road (secondary-highway) bridge over the Kafu River at approx. 1.3705°N, 31.8440°E, linking Bulyamushenyu in Kinoni sub-county, Nakaseke District to Miduuma in Kijunjuba", "agent_conf": "medium"}, {"pair": "BLZ004<->MEX023", "name": "Orange Walk (BLZ) <-> Quintana Roo (MEX), river: Hondo River (incl. Blue Creek tributary)", "osm": "True", "osm_crossings": "yes", "agent": "False", "agent_crossing": "", "agent_conf": "high"}, {"pair": "KEN018<->KEN039", "name": "Kitui (KEN) <-> Taita Taveta (KEN), river: Athi-Galana River (Athi-Galana-Sabaki system)", "osm": "False", "osm_crossings": "", "agent": "True", "agent_crossing": "Galana River Bridge (a.k.a. \"Lugard's Crossing\" / \"Sheldrick's Causeway\"), Tsavo East National Park — a fixed vehicular crossing on the Galana River immediately above Lugard Falls (~-3.04, 38.6965). O", "agent_conf": "high"}, {"pair": "UGA030<->UGA065", "name": "Gulu (UGA) <-> Lamwo (UGA), river: Aswa River (Achwa)", "osm": "False", "osm_crossings": "", "agent": "True", "agent_crossing": "\"Aswa Bridge\" (OSM bridge_ref B199), a paved secondary-road bridge over the Achwa/Aswa River at approx. 3.2991°N, 32.3624°E. South landing is in Gulu District (Aswa County side); north landing is in L", "agent_conf": "medium"}]
log('rechecking ' + ITEMS.length + ' disagreements')
const out = await parallel(ITEMS.map(d => () =>
  agent(prompt(d), { label:'RC:'+d.pair, phase:'Recheck', schema:SCHEMA, model:'sonnet', effort:'max' })
    .then(v => ({ pair: d.pair, name: d.name, osm: d.osm, agent: d.agent, recheck: v }))))
const done = out.filter(Boolean)
log('done ' + done.length + '/' + ITEMS.length)
return { batch:'b2rerun-recheck', n: done.length, results: done }
