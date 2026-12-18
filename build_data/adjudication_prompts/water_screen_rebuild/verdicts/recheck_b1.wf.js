export const meta = {
  name: 'bridge-recheck-b1',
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
const ITEMS = [{"pair": "IRL002<->IRL024", "name": "Cavan(IRL)<->Westmeath(IRL)", "osm": false, "osm_crossings": "", "agent": true, "agent_crossing": "Finnea Bridge (Bridge of Finnea/Finea), carrying the R394 ro", "agent_conf": "high"}, {"pair": "AZE032<->IRN001", "name": "Jalilabad(AZE)<->Ardebil(IRN)", "osm": true, "osm_crossings": "yes", "agent": false, "agent_crossing": "", "agent_conf": "medium"}, {"pair": "BRA012<->BRA013", "name": "Mato Grosso Do Sul(BRA)<->Minas Gerais(BRA)", "osm": false, "osm_crossings": "", "agent": true, "agent_crossing": "Ponte Presidente Tancredo de Almeida Neves (Ponte de Porto d", "agent_conf": "high"}, {"pair": "HUN015<->HUN019", "name": "Somogy(HUN)<->Veszprem(HUN)", "osm": true, "osm_crossings": "yes", "agent": false, "agent_crossing": "", "agent_conf": "high"}, {"pair": "MWI001<->MWI004", "name": "Central Region(MWI)<->Area under National Administration(MWI)", "osm": true, "osm_crossings": "yes", "agent": false, "agent_crossing": "", "agent_conf": "medium"}, {"pair": "MWI002<->MWI004", "name": "Northern Region(MWI)<->Area under National Administration(MWI)", "osm": true, "osm_crossings": "low_water_crossing; yes", "agent": false, "agent_crossing": "", "agent_conf": "high"}, {"pair": "MWI003<->MWI004", "name": "Southern Region(MWI)<->Area under National Administration(MWI)", "osm": true, "osm_crossings": "boardwalk", "agent": false, "agent_crossing": "", "agent_conf": "medium"}, {"pair": "SLV003<->SLV004", "name": "Chalatenango(SLV)<->Cuscatlan(SLV)", "osm": true, "osm_crossings": "Antiguo Puente Colima; Puente Colima", "agent": false, "agent_crossing": "", "agent_conf": "medium"}, {"pair": "TUR002<->TUR067", "name": "Adiyaman(TUR)<->Sanliurfa(TUR)", "osm": false, "osm_crossings": "", "agent": true, "agent_crossing": "Nissibi Bridge (Nissibi Köprüsü / Nissibi Euphrates Bridge) ", "agent_conf": "high"}, {"pair": "UGA091<->UGA095", "name": "Nebbi(UGA)<->Nwoya(UGA)", "osm": false, "osm_crossings": "", "agent": true, "agent_crossing": "Pakwach Bridge (Albert Nile Bridge), on the Karuma–Olwiyo–Pa", "agent_conf": "medium"}]
log('rechecking ' + ITEMS.length + ' disagreements')
const out = await parallel(ITEMS.map(d => () =>
  agent(prompt(d), { label:'RC:'+d.pair, phase:'Recheck', schema:SCHEMA, model:'sonnet' })
    .then(v => ({ pair: d.pair, name: d.name, osm: d.osm, agent: d.agent, recheck: v }))))
const done = out.filter(Boolean)
log('done ' + done.length + '/' + ITEMS.length)
return { batch:'b1-recheck', n: done.length, results: done }
