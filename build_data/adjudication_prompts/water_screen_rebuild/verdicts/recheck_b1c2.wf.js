export const meta = {
  name: 'bridge-recheck-b1c2',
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
const ITEMS = [{"pair": "VNM013<->VNM020", "name": "Can Tho(VNM)<->Dong Thap(VNM)", "osm": false, "osm_crossings": "", "agent": true, "agent_crossing": "Vàm Cống Bridge (Cầu Vàm Cống) — a 2.97 km cable-stayed road", "agent_conf": "high"}, {"pair": "GMB005<->GMB006", "name": "Lower River(GMB)<->North Bank(GMB)", "osm": false, "osm_crossings": "", "agent": true, "agent_crossing": "Senegambia Bridge (also called the Trans-Gambia Bridge), on ", "agent_conf": "high"}]
log('rechecking ' + ITEMS.length + ' disagreements')
const out = await parallel(ITEMS.map(d => () =>
  agent(prompt(d), { label:'RC:'+d.pair, phase:'Recheck', schema:SCHEMA, model:'sonnet' })
    .then(v => ({ pair: d.pair, name: d.name, osm: d.osm, agent: d.agent, recheck: v }))))
const done = out.filter(Boolean)
log('done ' + done.length + '/' + ITEMS.length)
return { batch:'b1c2-recheck', n: done.length, results: done }
