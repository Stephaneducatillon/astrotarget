/* node --test tests/test_engine.js
 * Valeurs de référence recoupées avec Skyfield + DE421 : satellite centré à moins de 30", heure à 5 ms près. */
const test = require("node:test"), assert = require("node:assert");
const E = require("../web/engine.js");
const tle = { name: "ISS", norad: 25544,
  line1: "1 25544U 98067A   14020.93268519  .00009878  00000-0  18200-3 0  5082",
  line2: "2 25544  51.6498 109.4756 0003572  55.9686 274.8005 15.49815350868473" };
const start = Date.UTC(2014, 0, 20), end = start + 30 * 86400000;
const run = (obs, radiusKm) => E.search({ tle, obs, start, end, radiusKm, minAlt: 10, bodies: ["sun", "moon"] });
const REF = [["moon",1390185566892,47.2612,3.4215],["moon",1390269098401,46.378,4.1824],["moon",1390352639184,46.1502,4.4075],["moon",1390632261671,44.8005,3.5013]];

test("premiers transits autour de Lyon", () => {
  const got = run({ lat: 45.76, lon: 4.84, h: 0.2 }, 200);
  REF.forEach(([body, time, lat, lon], i) => {
    assert.equal(got[i].body, body);
    assert.ok(Math.abs(got[i].time - time) < 20);
    assert.ok(Math.abs(got[i].best.lat - lat) < 0.002 && Math.abs(got[i].best.lon - lon) < 0.002);
  });
});
test("le meilleur point voit bien le transit, sans déplacement", () => {
  for (const r of run({ lat: 45.76, lon: 4.84, h: 0.2 }, 200)) {
    const again = run(r.best, 0).find((x) => Math.abs(x.time - r.time) < 1000 && x.body === r.body);
    assert.ok(again?.here.inside);
    assert.ok(Math.abs(again.here.duration - r.center.duration) < 0.02);
  }
});
