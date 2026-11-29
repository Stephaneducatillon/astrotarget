// Auto-test géométrique du moteur (pas de réseau nécessaire).
import * as Astronomy from 'astronomy-engine';
import { Ephemeris, findTransits, geodeticToEcef, instrumentInfo } from '../src/engine.js';

// TLE synthétique plausible (époque 29/11/2026) – sert uniquement à tester la géométrie
const L1 = '1 25544U 98067A   26333.50000000  .00012000  00000-0  21000-3 0  9990';
const L2 = '2 25544  51.6300 120.0000 0004500  80.0000 280.0000 15.50000000 10000';
const eph = new Ephemeris(L1, L2);
const obs = { lat: 48.8566, lon: 2.3522, altM: 35 };
const t0 = Date.UTC(2026, 10, 29, 0, 0, 0);
const T = performance.now();
const evs = await findTransits(eph, { ...obs, startMs: t0, days: 15, maxDistKm: 150, bodies: ['sun', 'moon'] });
console.log('calcul', ((performance.now() - T) / 1000).toFixed(2), 's —', evs.length, 'événements');
let fail = 0;
for (const e of evs) {
  // 1) depuis le point central, l'ISS doit être pile devant le centre de l'astre
  const C = geodeticToEcef(e.center.lat, e.center.lon, 0);
  const S = eph.iss(e.time), B = eph.bodyExact(e.body, e.time);
  const a = [S[0] - C[0], S[1] - C[1], S[2] - C[2]], b = [B[0] - C[0], B[1] - C[1], B[2] - C[2]];
  const cos = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / Math.hypot(...a) / Math.hypot(...b);
  const sepArcsec = Math.acos(Math.min(1, cos)) * 206265;
  // 2) altitude/azimut de l'astre comparés à astronomy-engine
  const time = Astronomy.MakeTime(new Date(e.time));
  const ob = new Astronomy.Observer(e.center.lat, e.center.lon, 0);
  const eq = Astronomy.Equator(e.body === 'sun' ? Astronomy.Body.Sun : Astronomy.Body.Moon, time, ob, true, true);
  const hor = Astronomy.Horizon(time, ob, eq.ra, eq.dec, null);
  const dAlt = Math.abs(hor.altitude - e.bodyAlt), dAz = Math.abs(((hor.azimuth - e.bodyAz + 540) % 360) - 180);
  const ok = sepArcsec < 5 && dAlt < 0.02 && dAz < 0.05;
  if (!ok) fail++;
  const ii = instrumentInfo({ focalMm: 250, sensorWmm: 5.57, sensorHmm: 3.13, pixelUm: 2.9 }, e);
  console.log(`${ok ? 'OK ' : 'ERR'} ${new Date(e.time).toISOString()} ${e.body.padEnd(4)} dist=${e.distKm.toFixed(1)}km az=${e.bearingFromObs.toFixed(0)}° alt=${e.bodyAlt.toFixed(1)}° dur=${e.durationS.toFixed(2)}s largeur=±${e.halfWidthKm?.toFixed(1)}km sep=${sepArcsec.toFixed(2)}" dAlt=${dAlt.toFixed(3)} dAz=${dAz.toFixed(3)} obsSees=${e.observer.sees} minSep=${e.observer.minSepDeg.toFixed(3)}° issPx=${ii.issPx.toFixed(0)} exp=1/${Math.round(1 / ii.maxExposureS)} pts=${e.track.length}`);
}
if (fail) { console.error(fail, 'échec(s)'); process.exit(1); }
console.log('Tous les contrôles géométriques sont OK');
