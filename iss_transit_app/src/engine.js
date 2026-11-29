// Moteur de calcul des transits de l'ISS devant le Soleil et la Lune.
//
// Principe : à chaque instant t, on trace la droite qui part du centre de
// l'astre (Soleil ou Lune), passe par l'ISS et coupe la surface terrestre
// (ellipsoïde WGS84). Le point d'impact P(t) est l'endroit d'où l'on voit
// l'ISS exactement devant le centre de l'astre. La suite des P(t) forme la
// « ligne centrale » du transit. On cherche ensuite le point de cette ligne
// le plus proche de l'observateur, puis on calcule la largeur de la bande de
// visibilité, la durée, les angles de pointage, etc.

import * as sat from './sat.js';
import * as Astronomy from 'astronomy-engine';

const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;
const AU_KM = 149597870.7;
const WGS_A = 6378.137;
const WGS_F = 1 / 298.257223563;
const WGS_B = WGS_A * (1 - WGS_F);
const WGS_E2 = WGS_F * (2 - WGS_F);
const SUN_RADIUS_KM = 696000;
const MOON_RADIUS_KM = 1737.4;
export const ISS_SIZE_M = 109; // envergure des panneaux solaires

// ---------------------------------------------------------------- vecteurs
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.sqrt(dot(a, a));
const unit = (a) => mul(a, 1 / norm(a));
const angle = (a, b) => {
  // angle robuste entre deux vecteurs
  const ua = unit(a), ub = unit(b);
  const d = sub(ua, ub), s = add(ua, ub);
  return 2 * Math.atan2(norm(d), norm(s));
};

// ------------------------------------------------------------- géodésie
export function geodeticToEcef(latDeg, lonDeg, hKm = 0) {
  const lat = latDeg * DEG, lon = lonDeg * DEG;
  const sl = Math.sin(lat), cl = Math.cos(lat);
  const N = WGS_A / Math.sqrt(1 - WGS_E2 * sl * sl);
  return [(N + hKm) * cl * Math.cos(lon), (N + hKm) * cl * Math.sin(lon), (N * (1 - WGS_E2) + hKm) * sl];
}

export function ecefToGeodetic(p) {
  const [x, y, z] = p;
  const lon = Math.atan2(y, x);
  const r = Math.hypot(x, y);
  let lat = Math.atan2(z, r * (1 - WGS_E2));
  let h = 0;
  for (let i = 0; i < 5; i++) {
    const sl = Math.sin(lat);
    const N = WGS_A / Math.sqrt(1 - WGS_E2 * sl * sl);
    h = r / Math.cos(lat) - N;
    lat = Math.atan2(z, r * (1 - WGS_E2 * N / (N + h)));
  }
  return { lat: lat * RAD, lon: lon * RAD, h };
}

// Repère local Est/Nord/Haut en un point géodésique
function enuBasis(latDeg, lonDeg) {
  const lat = latDeg * DEG, lon = lonDeg * DEG;
  const sl = Math.sin(lat), cl = Math.cos(lat), so = Math.sin(lon), co = Math.cos(lon);
  return {
    e: [-so, co, 0],
    n: [-sl * co, -sl * so, cl],
    u: [cl * co, cl * so, sl],
  };
}

export function altAz(basis, vec) {
  const u = unit(vec);
  const e = dot(u, basis.e), n = dot(u, basis.n), up = dot(u, basis.u);
  let az = Math.atan2(e, n) * RAD;
  if (az < 0) az += 360;
  return { alt: Math.asin(Math.max(-1, Math.min(1, up))) * RAD, az };
}

export function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371.0088;
  const dLat = (lat2 - lat1) * DEG, dLon = (lon2 - lon1) * DEG;
  const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * DEG) * Math.cos(lat2 * DEG) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

export function bearingDeg(lat1, lon1, lat2, lon2) {
  const p1 = lat1 * DEG, p2 = lat2 * DEG, dl = (lon2 - lon1) * DEG;
  const y = Math.sin(dl) * Math.cos(p2);
  const x = Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl);
  return (Math.atan2(y, x) * RAD + 360) % 360;
}

export function destinationPoint(lat, lon, bearing, distKm) {
  const R = 6371.0088, d = distKm / R, b = bearing * DEG;
  const p1 = lat * DEG, l1 = lon * DEG;
  const p2 = Math.asin(Math.sin(p1) * Math.cos(d) + Math.cos(p1) * Math.sin(d) * Math.cos(b));
  const l2 = l1 + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(p1), Math.cos(d) - Math.sin(p1) * Math.sin(p2));
  return { lat: p2 * RAD, lon: ((l2 * RAD + 540) % 360) - 180 };
}

// Intersection de la demi-droite S + t·u (t>0) avec l'ellipsoïde WGS84.
function rayEllipsoid(S, u) {
  const k = WGS_A / WGS_B;
  const s = [S[0], S[1], S[2] * k];
  const d = [u[0], u[1], u[2] * k];
  const a = dot(d, d), b = 2 * dot(s, d), c = dot(s, s) - WGS_A * WGS_A;
  const disc = b * b - 4 * a * c;
  if (disc < 0) return null;
  const sq = Math.sqrt(disc);
  const t1 = (-b - sq) / (2 * a);
  const t2 = (-b + sq) / (2 * a);
  const t = t1 > 0 ? t1 : (t2 > 0 ? t2 : null);
  if (t === null) return null;
  return add(S, mul(u, t));
}

// ------------------------------------------------------------- éphémérides
export class Ephemeris {
  constructor(tle1, tle2) {
    this.satrec = sat.twoline2satrec(tle1.trim(), tle2.trim());
    if (this.satrec.error) throw new Error('TLE invalide (code ' + this.satrec.error + ')');
    this.epoch = new Date((this.satrec.jdsatepoch + (this.satrec.jdsatepochF || 0) - 2440587.5) * 86400000);
    this._bodyCache = new Map();
  }

  // Position ECEF (km) de l'ISS à l'instant ms (temps Unix en ms)
  iss(ms) {
    const d = new Date(ms);
    const pv = sat.propagate(this.satrec, d);
    if (!pv || !pv.position || typeof pv.position === 'boolean') return null;
    const g = sat.gstime(d);
    const e = sat.eciToEcf(pv.position, g);
    return [e.x, e.y, e.z];
  }

  // Position ECEF exacte (km) du centre du Soleil ou de la Lune
  bodyExact(body, ms) {
    const time = Astronomy.MakeTime(new Date(ms));
    const v = body === 'sun' ? Astronomy.GeoVector(Astronomy.Body.Sun, time, true) : Astronomy.GeoMoon(time);
    const rot = Astronomy.Rotation_EQJ_EQD(time);
    const q = Astronomy.RotateVector(rot, v);
    const th = Astronomy.SiderealTime(time) * 15 * DEG;
    const c = Math.cos(th), s = Math.sin(th);
    return [(q.x * c + q.y * s) * AU_KM, (-q.x * s + q.y * c) * AU_KM, q.z * AU_KM];
  }

  // Version rapide pour le balayage grossier : position inertielle (EQD)
  // interpolée sur une grille de 10 min, puis rotation terrestre exacte.
  bodyFast(body, ms) {
    const STEP = 600000;
    const k0 = Math.floor(ms / STEP);
    const a = this._eqd(body, k0 * STEP), b = this._eqd(body, (k0 + 1) * STEP);
    const f = (ms - k0 * STEP) / STEP;
    const q = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    const th = sat.gstime(new Date(ms)); // GMST suffit pour le balayage grossier
    const c = Math.cos(th), s = Math.sin(th);
    return [q[0] * c + q[1] * s, -q[0] * s + q[1] * c, q[2]];
  }

  _eqd(body, ms) {
    const key = body + ms;
    let v = this._bodyCache.get(key);
    if (!v) {
      const time = Astronomy.MakeTime(new Date(ms));
      const g = body === 'sun' ? Astronomy.GeoVector(Astronomy.Body.Sun, time, true) : Astronomy.GeoMoon(time);
      const q = Astronomy.RotateVector(Astronomy.Rotation_EQJ_EQD(time), g);
      v = [q.x * AU_KM, q.y * AU_KM, q.z * AU_KM];
      this._bodyCache.set(key, v);
    }
    return v;
  }
}

// Point de la ligne centrale à l'instant ms (ou null si la droite manque la Terre)
function centerPoint(eph, body, ms, exact = true) {
  const S = eph.iss(ms);
  if (!S) return null;
  const B = exact ? eph.bodyExact(body, ms) : eph.bodyFast(body, ms);
  const u = unit(sub(S, B)); // de l'astre vers l'ISS, puis vers le sol
  const P = rayEllipsoid(S, u);
  if (!P) return null;
  return { P, S, B };
}

// Séparation angulaire (rad) ISS / centre de l'astre vue depuis le point ECEF O
function separation(eph, body, O, ms) {
  const S = eph.iss(ms);
  const B = eph.bodyExact(body, ms);
  if (!S) return Math.PI;
  return angle(sub(S, O), sub(B, O));
}

// Recherche du minimum d'une fonction unimodale (section dorée)
function golden(f, a, b, tol) {
  const g = (Math.sqrt(5) - 1) / 2;
  let c = b - g * (b - a), d = a + g * (b - a);
  let fc = f(c), fd = f(d);
  while (b - a > tol) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = f(c); }
    else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = f(d); }
  }
  const x = (a + b) / 2;
  return { x, fx: f(x) };
}

// Minimum de séparation vu depuis O autour de l'instant t0
function minSeparation(eph, body, O, t0, halfSpanMs = 20000) {
  // échantillonnage puis affinement
  let best = { t: t0, s: Infinity };
  for (let t = t0 - halfSpanMs; t <= t0 + halfSpanMs; t += 250) {
    const s = separation(eph, body, O, t);
    if (s < best.s) best = { t, s };
  }
  const r = golden((t) => separation(eph, body, O, t), best.t - 300, best.t + 300, 2);
  return { t: r.x, sep: r.fx };
}

// ------------------------------------------------------------- recherche
/**
 * Recherche les transits.
 * @param {Ephemeris} eph
 * @param {object} opt { lat, lon, altM, startMs, days, maxDistKm, bodies:['sun','moon'], minAltDeg }
 * @param {function} onProgress (fraction 0..1)
 */
export async function findTransits(eph, opt, onProgress = () => {}) {
  const { lat, lon, altM = 0, startMs = Date.now(), days = 15, maxDistKm = 50, bodies = ['sun', 'moon'], minAltDeg = 5 } = opt;
  const O = geodeticToEcef(lat, lon, altM / 1000);
  const basis = enuBasis(lat, lon);
  const endMs = startMs + days * 86400000;
  const STEP = 20000; // 20 s
  const reachKm = maxDistKm + 150; // marge pour le balayage grossier
  const candidates = [];

  const enu2 = (P) => { const d = sub(P, O); return [dot(d, basis.e), dot(d, basis.n)]; };
  const segDist = (a, b) => {
    // distance de l'origine au segment [a,b] dans le plan local
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const L2 = dx * dx + dy * dy;
    let t = L2 > 0 ? -(a[0] * dx + a[1] * dy) / L2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(a[0] + t * dx, a[1] + t * dy);
  };

  const totalSteps = Math.ceil((endMs - startMs) / STEP) * bodies.length;
  let done = 0;
  for (const body of bodies) {
    let prev = null;
    for (let t = startMs; t <= endMs; t += STEP) {
      done++;
      if (done % 4000 === 0) { onProgress(done / totalSteps * 0.8); await new Promise((r) => setTimeout(r, 0)); }
      const S = eph.iss(t);
      if (!S) { prev = null; continue; }
      // filtre rapide : l'ISS doit être au-dessus de l'horizon « élargi »
      const dS = sub(S, O);
      if (dot(unit(dS), basis.u) < -0.25) { prev = null; continue; }
      const B = eph.bodyFast(body, t);
      // l'astre doit être levé (à peu près) chez l'observateur
      if (dot(unit(sub(B, O)), basis.u) < Math.sin((minAltDeg - 6) * DEG)) { prev = null; continue; }
      const P = rayEllipsoid(S, unit(sub(S, B)));
      if (!P) { prev = null; continue; }
      const cur = { t, xy: enu2(P) };
      if (prev && cur.t - prev.t === STEP) {
        const d = segDist(prev.xy, cur.xy);
        const jump = Math.hypot(cur.xy[0] - prev.xy[0], cur.xy[1] - prev.xy[1]);
        if (d < reachKm && jump < 20000) candidates.push({ body, t0: prev.t, t1: cur.t });
      }
      prev = cur;
    }
  }

  // regroupement des candidats contigus
  candidates.sort((a, b) => a.t0 - b.t0);
  const groups = [];
  for (const c of candidates) {
    const g = groups[groups.length - 1];
    if (g && g.body === c.body && c.t0 <= g.t1 + 6 * STEP) g.t1 = Math.max(g.t1, c.t1);
    else groups.push({ ...c });
  }

  const results = [];
  for (let i = 0; i < groups.length; i++) {
    onProgress(0.8 + 0.2 * i / Math.max(1, groups.length));
    await new Promise((r) => setTimeout(r, 0));
    const ev = refine(eph, groups[i], { O, basis, lat, lon, maxDistKm, minAltDeg });
    if (ev) results.push(ev);
  }
  onProgress(1);
  // dédoublonnage : un même passage ne doit apparaître qu'une fois
  results.sort((a, b) => a.distKm - b.distKm);
  const unique = [];
  for (const r of results) {
    if (!unique.some((u) => u.body === r.body && Math.abs(u.time - r.time) < 180000)) unique.push(r);
  }
  unique.sort((a, b) => a.time - b.time);
  return unique;
}

function refine(eph, g, ctx) {
  const { O, lat, lon, maxDistKm, minAltDeg } = ctx;
  const body = g.body;
  const dist = (t) => {
    const c = centerPoint(eph, body, t);
    return c ? norm(sub(c.P, O)) : 1e9;
  };
  // balayage fin (0,5 s) puis section dorée
  let best = { t: g.t0, d: Infinity };
  for (let t = g.t0 - 20000; t <= g.t1 + 20000; t += 500) {
    const d = dist(t);
    if (d < best.d) best = { t, d };
  }
  if (best.d > 1e8) return null;
  const r = golden(dist, best.t - 600, best.t + 600, 1);
  const tC = r.x;
  const c = centerPoint(eph, body, tC);
  if (!c) return null;
  const Pg = ecefToGeodetic(c.P);
  const distKm = haversineKm(lat, lon, Pg.lat, Pg.lon);
  if (distKm > maxDistKm) return null;

  // Conditions vues depuis le point central
  const bP = enuBasis(Pg.lat, Pg.lon);
  const bodyDir = sub(c.B, c.P);
  const issDir = sub(c.S, c.P);
  const hz = altAz(bP, bodyDir);
  if (hz.alt < minAltDeg) return null;
  const bodyDistKm = norm(bodyDir);
  const issRangeKm = norm(issDir);
  const rBody = Math.asin((body === 'sun' ? SUN_RADIUS_KM : MOON_RADIUS_KM) / bodyDistKm);

  // vitesse angulaire relative ISS / astre vue du point central
  const dt = 500;
  const sepVec = (t) => {
    const S = eph.iss(t), B = eph.bodyExact(body, t);
    return sub(unit(sub(S, c.P)), unit(sub(B, c.P)));
  };
  const wRel = norm(sub(sepVec(tC + dt), sepVec(tC - dt))) / (2 * dt / 1000); // rad/s
  const issW = angle(sub(eph.iss(tC + dt), c.P), sub(eph.iss(tC - dt), c.P)) / (2 * dt / 1000);
  const durationS = 2 * rBody / wRel;
  // sens du déplacement de l'ISS sur le disque (0° = vers le zénith, 90° = vers la droite)
  const bU = unit(bodyDir);
  const upSky = unit(sub(bP.u, mul(bU, dot(bP.u, bU))));
  const rightSky = [bU[1] * upSky[2] - bU[2] * upSky[1], bU[2] * upSky[0] - bU[0] * upSky[2], bU[0] * upSky[1] - bU[1] * upSky[0]];
  const mv = sub(sepVec(tC + dt), sepVec(tC - dt));
  const motionAngle = (Math.atan2(dot(mv, rightSky), dot(mv, upSky)) * RAD + 360) % 360;

  // direction de la ligne centrale au sol
  const cA = centerPoint(eph, body, tC - 1000), cB = centerPoint(eph, body, tC + 1000);
  let trackBearing = null, groundSpeed = null, halfWidthKm = null;
  if (cA && cB) {
    const gA = ecefToGeodetic(cA.P), gB = ecefToGeodetic(cB.P);
    trackBearing = bearingDeg(gA.lat, gA.lon, gB.lat, gB.lon);
    groundSpeed = haversineKm(gA.lat, gA.lon, gB.lat, gB.lon) / 2;
    // largeur : on se décale de 1 km perpendiculairement et on mesure
    // l'augmentation de la séparation minimale
    const q = destinationPoint(Pg.lat, Pg.lon, (trackBearing + 90) % 360, 1);
    const Q = geodeticToEcef(q.lat, q.lon, 0);
    const ms = minSeparation(eph, body, Q, tC, 5000);
    if (ms.sep > 0) halfWidthKm = rBody / ms.sep;
  }

  // Situation de l'observateur lui-même
  const obsMin = minSeparation(eph, body, O, tC, 30000);
  const obsHz = altAz(ctx.basis, sub(eph.bodyExact(body, obsMin.t), O));
  const obsSees = obsMin.sep <= rBody && obsHz.alt > 0;

  // Côté de la ligne où se trouve l'observateur & tracé de la bande
  const track = [];
  const span = Math.max(4000, Math.min(120000, ((maxDistKm + 60) / Math.max(groundSpeed || 1, 0.5)) * 1000));
  const stepMs = Math.max(100, span / 60);
  for (let t = tC - span; t <= tC + span; t += stepMs) {
    const cc = centerPoint(eph, body, t);
    if (!cc) continue;
    const gg = ecefToGeodetic(cc.P);
    if (haversineKm(lat, lon, gg.lat, gg.lon) > maxDistKm + 80) continue;
    track.push({ t, lat: gg.lat, lon: gg.lon });
  }

  // Phase lunaire / illumination
  let phase = null;
  if (body === 'moon') {
    const ill = Astronomy.Illumination(Astronomy.Body.Moon, Astronomy.MakeTime(new Date(tC)));
    phase = ill.phase_fraction;
  }
  // Soleil au-dessus de l'horizon au point central ? (jour/nuit)
  const sunHz = altAz(bP, sub(eph.bodyExact('sun', tC), c.P));
  // L'ISS est-elle éclairée par le Soleil ?
  const issSunlit = isSunlit(c.S, eph.bodyExact('sun', tC));

  return {
    body,
    time: tC,
    center: { lat: Pg.lat, lon: Pg.lon },
    distKm,
    bearingFromObs: bearingDeg(lat, lon, Pg.lat, Pg.lon),
    bodyAlt: hz.alt,
    bodyAz: hz.az,
    bodyDiamDeg: 2 * rBody * RAD,
    issRangeKm,
    issSizeArcsec: (ISS_SIZE_M / 1000 / issRangeKm) * RAD * 3600,
    issAngularSpeedDegS: issW * RAD,
    relAngularSpeedDegS: wRel * RAD,
    durationS,
    motionAngle,
    trackBearing,
    groundSpeedKmS: groundSpeed,
    halfWidthKm,
    observer: {
      sees: obsSees,
      minSepDeg: obsMin.sep * RAD,
      time: obsMin.t,
      bodyAlt: obsHz.alt,
      bodyAz: obsHz.az,
    },
    track,
    moonPhase: phase,
    sunAltAtCenter: sunHz.alt,
    issSunlit,
  };
}

function isSunlit(S, Sun) {
  // ombre cylindrique simple
  const u = unit(Sun);
  const proj = dot(S, u);
  if (proj > 0) return true;
  const perp = norm(sub(S, mul(u, proj)));
  return perp > WGS_A;
}

// ------------------------------------------------------------- instrument
export function instrumentInfo(inst, ev) {
  // inst : { focalMm, sensorWmm, sensorHmm, pixelUm }
  const f = inst.focalMm;
  const fovW = 2 * Math.atan(inst.sensorWmm / (2 * f)) * RAD;
  const fovH = 2 * Math.atan(inst.sensorHmm / (2 * f)) * RAD;
  const pixScaleArcsec = (inst.pixelUm / 1000 / f) * RAD * 3600;
  const out = { fovW, fovH, pixScaleArcsec };
  if (ev) {
    out.bodyPx = (ev.bodyDiamDeg * 3600) / pixScaleArcsec;
    out.issPx = ev.issSizeArcsec / pixScaleArcsec;
    out.fits = ev.bodyDiamDeg <= Math.min(fovW, fovH);
    // exposition max pour un flou de bougé ≤ 1 pixel
    out.maxExposureS = pixScaleArcsec / 3600 / ev.relAngularSpeedDegS;
    out.crossFrameS = Math.min(fovW, fovH) / ev.relAngularSpeedDegS;
  }
  return out;
}
