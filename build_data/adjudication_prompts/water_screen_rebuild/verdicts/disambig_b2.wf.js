export const meta = {
  name: 'bridge-disambig-b2',
  description: 'Final disambiguation: does a fixed crossing exist on the actual shared border reach?',
  phases: [ { title: 'Disambig' } ],
}
const SCHEMA = { type:'object', additionalProperties:false,
  required:['has_bridge_on_shared_reach','crossing','lat','lon','confidence','evidence'],
  properties:{
    has_bridge_on_shared_reach:{type:'boolean'},
    crossing:{type:'string'},
    lat:{type:'number'}, lon:{type:'number'},
    confidence:{type:'string', enum:['low','medium','high']},
    evidence:{type:'string'} } }
function prompt(d) {
  return 'BRIDGE DISAMBIGUATION (final verification layer). The pair ' + d.name +
    ' was classified has_bridge=true citing "' + d.cited + '", but a deterministic province-polygon test ' +
    'on the World Bank ADM1 geometry shows that crossing is NOT on this pair\'s shared border: ' + d.polygon_evidence + '\n' +
    'QUESTION: is there any road/rail bridge, causeway, dam-top road, or tunnel located ON THE SHARED BORDER REACH ' +
    'between exactly these two units (both ends landing in the two named units)? The previously cited structure ' +
    'appears to belong to a different unit pair or an off-border river reach — do not re-cite it unless you can ' +
    'show the World Bank boundary actually runs through it. Ferries, fords, boardwalks, footbridges do not count. ' +
    'Check where the shared boundary segment actually runs (it may follow the river only for part of its course) ' +
    'and look for crossings on that specific segment. If none exists, answer has_bridge_on_shared_reach=false. ' +
    'Give coordinates of the crossing you cite (or 0,0 if none). Cite sources.'
}
const ITEMS = [
 {"pair":"AGO006<->AGO007","name":"Cuanza Norte (AGO) <-> Cuanza Sul (AGO) across the Cuanza (Kwanza) River",
  "cited":"EN120 Kwanza crossings near Dondo: the 1932 Ponte Filomeno da Camara (now submerged/disused per OSM) and its ~138 m replacement bridge 1.3 km SE",
  "polygon_evidence":"both bridge sites land ~5-6 km INSIDE Cuanza Norte; the WB Cuanza Norte/Cuanza Sul boundary is 5.2-6.1 km away from them. The shared border follows the Kwanza on a DIFFERENT reach than the EN120 crossing point."},
 {"pair":"HRV007<->SVN011","name":"Krapina-Zagorje (HRV) <-> Spodnjeposavska (SVN) across the Sutla/Sotla River",
  "cited":"a secondary-road bridge over the Sutla at Polje pri Bistrici",
  "polygon_evidence":"the pinned bridge lands in SVN010 Savinjska (3.8 km from Spodnjeposavska) - it belongs to the Krapina-Zagorje<->Savinjska pair, which is already classified separately. The Krapina-Zagorje<->SPODNJEPOSAVSKA shared segment is further south along the Sotla."},
 {"pair":"UGA030<->UGA098","name":"Gulu (UGA) <-> Pader (UGA) across the Aswa (Achwa) River",
  "cited":"Aswa Bridge on road B199 (bridge:name=Aswa Bridge)",
  "polygon_evidence":"the pinned Aswa Bridge lands inside Gulu, 22 km from Pader - it crosses the Aswa on a reach bordering a different district. The Gulu<->Pader shared segment along the Aswa is elsewhere. NOTE: post-2019 Uganda splits (e.g. Omoro carved from Gulu) mean road sources may describe crossings under old district names; judge against the WB unit extents."},
]
log('disambiguating ' + ITEMS.length + ' polygon-test failures')
const out = await parallel(ITEMS.map(d => () =>
  agent(prompt(d), { label:'D:'+d.pair, phase:'Disambig', schema:SCHEMA, model:'sonnet' })
    .then(v => ({ pair:d.pair, disambig:v }))))
const done = out.filter(Boolean)
log('done ' + done.length + '/' + ITEMS.length)
return { batch:'b2-disambig', n: done.length, results: done }
