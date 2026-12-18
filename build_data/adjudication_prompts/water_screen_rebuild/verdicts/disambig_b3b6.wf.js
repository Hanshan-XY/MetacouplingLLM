export const meta = {
  name: 'bridge-disambig-b3b6',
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
    'between exactly these two units (both ends landing in the two named units, or spanning the water strip between ' +
    'their WB polygons)? The previously cited structure appears to belong to a different unit pair or an off-border ' +
    'reach — do not re-cite it unless you can show the World Bank boundary actually runs through it. Ferries, fords, ' +
    'boardwalks, footbridges do not count. Check where the shared boundary segment actually runs (it may follow the ' +
    'river only for part of its course) and look for crossings on that specific segment. If none exists, answer ' +
    'has_bridge_on_shared_reach=false. Give coordinates of the crossing you cite (or 0,0 if none). Cite sources.'
}
const ITEMS = [
 {"pair":"HUN001<->HUN017","name":"Bacs-Kiskun (HUN) <-> Tolna (HUN) across the Danube",
  "cited":"Turr Istvan hid at Baja (road+rail Danube bridge)",
  "polygon_evidence":"the Baja bridge pin lands wholly inside Bacs-Kiskun, 5.0 km from the WB Tolna polygon - Baja municipality appears to span both banks there, so this bridge may not touch Tolna at all. The agent itself flagged an alternative: Beszedes Jozsef hid at Dunafoldvar (46.8105, 18.9331), road-only. Test BOTH candidates against the actual Bacs-Kiskun/Tolna shared reach."},
 {"pair":"UGA020<->UGA095","name":"Buliisa (UGA) <-> Nwoya (UGA) across the Victoria Nile",
  "cited":"a tertiary-road bridge (OSM way 1105112197)",
  "polygon_evidence":"the pin lands inside MASINDI district (UGA074), 3.2 km from Buliisa - it belongs to a different unit pair. Note post-2019 Uganda district splits; judge against WB unit extents."},
 {"pair":"AZE053<->AZE063","name":"Sabirabad (AZE) <-> Shirvan (AZE) across the Kura River",
  "cited":"a Kura crossing near 39.95, 48.884",
  "polygon_evidence":"the pin lands inside HAJIGABUL (AZE028), 2.4 km from Sabirabad and 1.3 km from Shirvan - likely the wrong reach or a diagonal neighbour's crossing."},
 {"pair":"CHN022<->CHN025","name":"Shaanxi (CHN) <-> Shanxi (CHN) across the Yellow River",
  "cited":"Longmen Yellow River Bridge (Longmen Huanghe Daqiao)",
  "polygon_evidence":"the pin lands inside Shanxi, 3.3 km from the WB Shaanxi polygon - either a WB-geometry offset at the Longmen gorge or the wrong structure. The Shaanxi-Shanxi border IS the Yellow River for hundreds of km; verify whether THIS bridge spans the border reach (both banks in different provinces) and if not name one that does."},
 {"pair":"CIV026<->CIV029","name":"Comoe (CIV) <-> Lacs (CIV) across the Comoe River",
  "cited":"an A1 primary-road bridge",
  "polygon_evidence":"the pin lands inside LAGUNES (CIV030), 6.8 km from Lacs - wrong district pair. Find a crossing on the actual Comoe<->Lacs shared reach if one exists."},
 {"pair":"EGY014<->EGY018","name":"Kalyoubia (EGY) <-> Menoufia (EGY) across the Damietta branch of the Nile",
  "cited":"a rail bridge (OSM way 702604776) near 30.200, 31.132",
  "polygon_evidence":"the pin lands inside Kalyoubia, 3.7 km from the WB Menoufia polygon - likely a crossing of the Damietta branch wholly within Kalyoubia, not on the Kalyoubia/Menoufia shared reach."},
 {"pair":"LAO013<->LAO015","name":"Vientiane province (LAO) <-> Xaignabouri (LAO) across the Mekong",
  "cited":"a Route 11 trunk bridge near 18.069, 101.691",
  "polygon_evidence":"the pin lands inside Vientiane province, 26.9 km from the WB Xaignabouri polygon - clearly not the border crossing. The Vientiane<->Xaignabouri border is the Mekong; check whether ANY fixed crossing (e.g. a Mekong bridge on the Route 11 corridor at Sanakham/Kenethao, or Pak Lay area) spans the actual shared reach - both ends in the two named provinces."},
 {"pair":"POL009<->POL013","name":"Podkarpackie (POL) <-> Swietokrzyskie (POL) across the Vistula/San confluence area",
  "cited":"Most w Sandomierzu (the Sandomierz Vistula bridge)",
  "polygon_evidence":"the pin lands inside Swietokrzyskie, 2.6 km from the WB Podkarpackie polygon - at Sandomierz both banks may be Swietokrzyskie; the Podkarpackie border starts nearby. Verify whether any Vistula/San crossing lands in BOTH voivodeships on their shared reach."},
]
log('disambiguating ' + ITEMS.length + ' polygon-test failures')
const out = await parallel(ITEMS.map(d => () =>
  agent(prompt(d), { label:'D:'+d.pair, phase:'Disambig', schema:SCHEMA, model:'sonnet' })
    .then(v => ({ pair:d.pair, disambig:v }))))
const done = out.filter(Boolean)
log('done ' + done.length + '/' + ITEMS.length)
return { batch:'b3b6-disambig', n: done.length, results: done }
