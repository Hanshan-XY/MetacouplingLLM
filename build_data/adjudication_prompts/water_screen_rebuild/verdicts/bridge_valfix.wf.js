export const meta = {
  name: 'water-bridge-valfix',
  description: 'has_bridge classification for valfix shipping water-only additions (fixed-crossing rule)',
  phases: [ { title: 'Bridge' } ],
}
const SCHEMA = { type:'object', additionalProperties:false,
  required:['has_bridge','crossing','confidence','evidence'],
  properties:{
    has_bridge:{type:'boolean'},
    crossing:{type:'string', description:'name/location of the fixed crossing, or empty'},
    confidence:{type:'string', enum:['low','medium','high']},
    evidence:{type:'string'} } }
function prompt(p) {
  return 'Determine whether a FIXED CROSSING open to traffic spans the water border between ' +
    p.name_a + ' (' + p.iso_a + ', ' + p.a + ') and ' + p.name_b + ' (' + p.iso_b + ', ' + p.b + '), ' +
    'whose shared border is classified water-only (' + p.water_type + ': ' + p.water_body + '). ' +
    'RULES: a fixed crossing = road or rail BRIDGE, CAUSEWAY, DAM-TOP ROAD, or TUNNEL that lands in BOTH units. ' +
    'Ferries do NOT count (interruptible service, not fixed). A structurally complete bridge on a politically ' +
    'closed border DOES count; under-construction or proposed crossings do NOT. ' +
    'Research with web sources (OSM, official road networks, news of bridge openings); name the specific crossing ' +
    'and where it lands. If evidence is thin, has_bridge=false with confidence=low rather than guessing.'
}
const ITEMS = [{"a": "ITA005", "b": "ITA020", "name_a": "Emilia-romagna", "iso_a": "ITA", "name_b": "Veneto", "iso_b": "ITA", "water_type": "river", "water_body": "Po River"}]
log('bridge-classifying ' + ITEMS.length + ' pairs')
const out = await parallel(ITEMS.map(it => () =>
  agent(prompt(it), { label:'B:'+it.a+'-'+it.b, phase:'Bridge', schema:SCHEMA, model:'sonnet' })
    .then(v => ({ pair: it.a+'<->'+it.b, meta: it, bridge: v }))))
const done = out.filter(Boolean)
log('done ' + done.length + '/' + ITEMS.length)
return { batch:'valfix-bridge', n: done.length, results: done }
