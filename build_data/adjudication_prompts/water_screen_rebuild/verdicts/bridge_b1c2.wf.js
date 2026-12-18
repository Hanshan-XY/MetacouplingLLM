export const meta = {
  name: 'water-bridge-b1c2',
  description: 'has_bridge classification for b1c2 shipping water-only additions (fixed-crossing rule)',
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
const ITEMS = [{"a": "VNM007", "b": "VNM058", "name_a": "Ben Tre", "iso_a": "VNM", "name_b": "Tien Giang", "iso_b": "VNM", "water_type": "river", "water_body": "Tien River (Sông Tiền) / Cửa Đại-Mỹ Tho distributary channel"}, {"a": "VNM058", "b": "VNM061", "name_a": "Tien Giang", "iso_a": "VNM", "name_b": "Vinh Long", "iso_b": "VNM", "water_type": "river", "water_body": "Tien River (Sông Tiền, a main Mekong distributary)"}, {"a": "ROU019", "b": "ROU039", "name_a": "Galaţi", "iso_a": "ROU", "name_b": "Tulcea", "iso_b": "ROU", "water_type": "river", "water_body": "Danube River"}, {"a": "VNM013", "b": "VNM020", "name_a": "Can Tho", "iso_a": "VNM", "name_b": "Dong Thap", "iso_b": "VNM", "water_type": "river", "water_body": "Hau River (Sông Hậu / Bassac)"}, {"a": "CHE011", "b": "CHE013", "name_a": "Jura", "iso_a": "CHE", "name_b": "Neuchatel", "iso_b": "CHE", "water_type": "lake", "water_body": "Lac de Biaufond"}, {"a": "GMB005", "b": "GMB006", "name_a": "Lower River", "iso_a": "GMB", "name_b": "North Bank", "iso_b": "GMB", "water_type": "river", "water_body": "River Gambia"}, {"a": "GMB003", "b": "GMB006", "name_a": "Central River South", "iso_a": "GMB", "name_b": "North Bank", "iso_b": "GMB", "water_type": "river", "water_body": "River Gambia"}, {"a": "DEU004", "b": "DEU009", "name_a": "Brandenburg", "iso_a": "DEU", "name_b": "Niedersachsen", "iso_b": "DEU", "water_type": "river", "water_body": "Elbe"}, {"a": "VNM013", "b": "VNM061", "name_a": "Can Tho", "iso_a": "VNM", "name_b": "Vinh Long", "iso_b": "VNM", "water_type": "river", "water_body": "Hau River (Bassac)"}, {"a": "VNM028", "b": "VNM061", "name_a": "Hau Giang", "iso_a": "VNM", "name_b": "Vinh Long", "iso_b": "VNM", "water_type": "river", "water_body": "Hau River (Bassac River, southern Mekong distributary)"}, {"a": "VNM051", "b": "VNM059", "name_a": "Soc Trang", "iso_a": "VNM", "name_b": "Tra Vinh", "iso_b": "VNM", "water_type": "river", "water_body": "Hau River (Song Hau / Bassac River, lower Mekong distributary)"}, {"a": "MDA006", "b": "ROU039", "name_a": "Cahul", "iso_a": "MDA", "name_b": "Tulcea", "iso_b": "ROU", "water_type": "river", "water_body": "Danube"}, {"a": "KHM006", "b": "KHM018", "name_a": "Kampong Thom", "iso_a": "KHM", "name_b": "Pursat", "iso_b": "KHM", "water_type": "lake", "water_body": "Tonle Sap Lake"}]
log('bridge-classifying ' + ITEMS.length + ' pairs')
const out = await parallel(ITEMS.map(it => () =>
  agent(prompt(it), { label:'B:'+it.a+'-'+it.b, phase:'Bridge', schema:SCHEMA, model:'sonnet' })
    .then(v => ({ pair: it.a+'<->'+it.b, meta: it, bridge: v }))))
const done = out.filter(Boolean)
log('done ' + done.length + '/' + ITEMS.length)
return { batch:'b1c2-bridge', n: done.length, results: done }
