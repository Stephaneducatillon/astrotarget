/* Moteur de calcul des transits (fonctionne dans un Web Worker et sous Node).
 *
 * Principe : à chaque instant, la droite [centre du Soleil/de la Lune -> satellite]
 * est prolongée jusqu'au sol. Le point touché décrit la « ligne centrale » du
 * transit. Un transit est retenu si cette ligne passe assez près de l'observateur.
 * Tous les vecteurs sont en kilomètres, dans le repère terrestre tournant (ECEF).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory(require("./vendor/satellite.min.js"), require("./vendor/astronomy.browser.min.js"));
  } else {
    root.TransitEngine = factory(root.satellite, root.Astronomy);
  }
})(typeof self !== "undefined" ? self : this, function (sat, Astro) {
  "use strict";

  const A = 6378.137, F = 1 / 298.257223563, B = A * (1 - F), E2 = F * (2 - F);
  const AU = 149597870.7, DEG = Math.PI / 180;
  const BODIES = { sun: { id: "Sun", radius: 695700 }, moon: { id: "Moon", radius: 1737.4 } };
  const NODE_MS = 600000; // pas de la table d'éphémérides Soleil/Lune

  // ── Vecteurs ──────────────────────────────────────────────────────────────
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
  const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => Math.sqrt(dot(a, a));
  const unit = (a) => mul(a, 1 / norm(a));
  const angle = (a, b) => Math.atan2(norm(cross(a, b)), dot(a, b));
  const rotZ = (v, th) => {
    const c = Math.cos(th), s = Math.sin(th);
    return [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]];
  };

  // ── Géodésie ──────────────────────────────────────────────────────────────
  function geoToEcef(lat, lon, hKm) {
    const p = lat * DEG, l = lon * DEG, s = Math.sin(p), n = A / Math.sqrt(1 - E2 * s * s);
    return [(n + hKm) * Math.cos(p) * Math.cos(l), (n + hKm) * Math.cos(p) * Math.sin(l), (n * (1 - E2) + hKm) * s];
  }
  function ecefToGeo(v) {
    const r = Math.hypot(v[0], v[1]);
    let p = Math.atan2(v[2], r * (1 - E2)), h = 0;
    for (let i = 0; i < 6; i++) {
      const s = Math.sin(p), n = A / Math.sqrt(1 - E2 * s * s);
      h = r * Math.cos(p) + v[2] * s - A * A / n;
      p = Math.atan2(v[2] + E2 * n * s, r);
    }
    return { lat: p / DEG, lon: Math.atan2(v[1], v[0]) / DEG, h };
  }
  function enu(obs) {
    const sp = Math.sin(obs.lat * DEG), cp = Math.cos(obs.lat * DEG);
    const sl = Math.sin(obs.lon * DEG), cl = Math.cos(obs.lon * DEG);
    return { e: [-sl, cl, 0], n: [-sp * cl, -sp * sl, cp], u: [cp * cl, cp * sl, sp] };
  }
  function altAz(vec, f) {
    const d = unit(vec);
    return { alt: Math.asin(dot(d, f.u)) / DEG, az: (Math.atan2(dot(d, f.e), dot(d, f.n)) / DEG + 360) % 360 };
  }
  // Première intersection d'une droite avec l'ellipsoïde (rehaussé de hKm).
  function hitGround(p, d, hKm) {
    const a = A + hKm, b = B + hKm;
    const P = [p[0] / a, p[1] / a, p[2] / b], D = [d[0] / a, d[1] / a, d[2] / b];
    const qa = dot(D, D), qb = dot(P, D), qc = dot(P, P) - 1, disc = qb * qb - qa * qc;
    if (disc < 0) return null;
    const k = (-qb - Math.sqrt(disc)) / qa;
    return k > 0 ? { point: add(p, d, k), dist: k } : null;
  }

  // ── Éphémérides ───────────────────────────────────────────────────────────
  function makeEphemeris() {
    const cache = new Map();
    function node(i) {
      let n = cache.get(i);
      if (!n) {
        const time = Astro.MakeTime(new Date(i * NODE_MS));
        const rot = Astro.Rotation_EQJ_EQD(time);
        const pos = {};
        for (const k in BODIES) {
          const v = Astro.RotateVector(rot, Astro.GeoVector(BODIES[k].id, time, true));
          pos[k] = [v.x * AU, v.y * AU, v.z * AU];
        }
        n = { pos, gast: Astro.SiderealTime(time) * 15 * DEG };
        cache.set(i, n);
      }
      return n;
    }
    // Position ECEF ; interpolation linéaire en repère inertiel (erreur < 0,2 km pour la Lune).
    return function body(key, ms) {
      const x = ms / NODE_MS, i = Math.floor(x), f = x - i, a = node(i), b = node(i + 1);
      let dg = b.gast - a.gast;
      if (dg < 0) dg += 2 * Math.PI;
      return rotZ(add(mul(a.pos[key], 1 - f), b.pos[key], f), a.gast + f * dg);
    };
  }
  function satEcef(rec, ms) {
    const d = new Date(Math.floor(ms)), frac = ms - Math.floor(ms);
    const pv = sat.propagate(rec, d);
    if (!pv || !pv.position || !isFinite(pv.position.x)) return null;
    const p = pv.position, v = pv.velocity, dt = frac / 1000;
    // Date est limitée à la milliseconde : le reste est rattrapé avec la vitesse.
    return rotZ([p.x + v.x * dt, p.y + v.y * dt, p.z + v.z * dt], sat.gstime(d) + dt * 7.2921159e-5);
  }

  // Minimum d'une fonction unimodale sur [a, b], après balayage grossier.
  function minimize(fn, a, b, n = 40) {
    let bi = 0, bv = Infinity;
    const h = (b - a) / n;
    for (let i = 0; i <= n; i++) { const v = fn(a + i * h); if (v < bv) { bv = v; bi = i; } }
    if (bv === Infinity) return null;
    let lo = Math.max(a, a + (bi - 1) * h), hi = Math.min(b, a + (bi + 1) * h);
    const g = (Math.sqrt(5) - 1) / 2;
    while (hi - lo > 0.5) {
      const x1 = hi - g * (hi - lo), x2 = lo + g * (hi - lo);
      if (fn(x1) <= fn(x2)) hi = x2; else lo = x1;
    }
    const x = (lo + hi) / 2;
    return { x, v: fn(x) };
  }

  function makeContext(tle) {
    const rec = sat.twoline2satrec(tle.line1, tle.line2);
    if (rec.error) throw new Error("Éléments orbitaux invalides");
    const body = makeEphemeris();
    // Point de la ligne centrale à l'instant ms
    function shadow(key, ms, hKm) {
      const s = satEcef(rec, ms);
      if (!s) return null;
      const d = unit(sub(s, body(key, ms)));
      const hit = hitGround(s, d, hKm);
      return hit && { s, d, point: hit.point, dist: hit.dist };
    }
    function look(key, ms, obsV) {
      const s = satEcef(rec, ms);
      if (!s) return null;
      const vs = sub(s, obsV), vb = sub(body(key, ms), obsV);
      return { vs, vb, sep: angle(vs, vb), rad: Math.asin(BODIES[key].radius / norm(vb)), range: norm(vs), s };
    }
    return { rec, body, shadow, look };
  }

  // Le satellite est-il éclairé par le Soleil ? (ombre cylindrique de la Terre)
  function isSunlit(s, sunV) {
    const u = unit(sunV), along = dot(s, u);
    return along > 0 || norm(add(s, u, -along)) > 6371;
  }

  /* Circonstances du transit pour un observateur donné, autour de l'instant t0. */
  function circumstances(ctx, key, obs, t0, halfMs = 60000) {
    const o = geoToEcef(obs.lat, obs.lon, obs.h || 0), f = enu(obs);
    const sepAt = (t) => { const l = ctx.look(key, t, o); return l ? l.sep : Infinity; };
    const m = minimize(sepAt, t0 - halfMs, t0 + halfMs);
    if (!m) return null;
    const l = ctx.look(key, m.x, o), pos = altAz(l.vb, f);
    const inside = l.sep < l.rad;
    let start = null, end = null;
    if (inside) {
      const edge = (dir) => {
        let a = 0, b = 50;
        const out = (d) => { const q = ctx.look(key, m.x + dir * d, o); return q.sep > q.rad; };
        while (!out(b) && b < 600000) b *= 2;
        for (let i = 0; i < 40; i++) { const c = (a + b) / 2; if (out(c)) b = c; else a = c; }
        return m.x + dir * b;
      };
      start = edge(-1); end = edge(1);
    }
    // Trajectoire apparente, zénith en haut, en rayons de l'astre.
    const right = (t) => {
      const q = ctx.look(key, t, o), d = unit(q.vb), x = unit(cross(d, f.u)), y = cross(x, d), w = unit(q.vs);
      return [dot(w, x) / Math.sin(q.rad), dot(w, y) / Math.sin(q.rad)];
    };
    const p0 = right(m.x - 20), p1 = right(m.x + 20);
    const vis = l.vs && altAz(l.vs, f);
    return {
      time: m.x, sepArcmin: l.sep / DEG * 60, radiusArcmin: l.rad / DEG * 60, inside,
      start, end, duration: inside ? (end - start) / 1000 : 0,
      bodyAlt: pos.alt, bodyAz: pos.az, satAlt: vis.alt, rangeKm: l.range,
      pathPoint: right(m.x), pathVel: [(p1[0] - p0[0]) / 0.04, (p1[1] - p0[1]) / 0.04],
      sunlit: isSunlit(l.s, ctx.body("sun", m.x)),
      sunAlt: altAz(sub(ctx.body("sun", m.x), o), f).alt,
    };
  }

  /* Ligne centrale et bords de la bande autour de l'instant t0. */
  function groundPath(ctx, key, t0, obs, reachKm, minAlt) {
    const h = obs.h || 0, o = geoToEcef(obs.lat, obs.lon, h);
    const center = [], left = [], right = [];
    const geo = (v) => { const g = ecefToGeo(v); return [g.lat, g.lon]; };
    const one = (t) => {
      const s = ctx.shadow(key, t, h), s2 = ctx.shadow(key, t + 100, h);
      if (!s || !s2) return null;
      const g = ecefToGeo(s.point), up = enu(g).u;
      if (Math.asin(-dot(s.d, up)) / DEG < Math.max(1, minAlt - 3)) return null;
      const dv = sub(add(s2.s, s2.d, s.dist), add(s.s, s.d, s.dist));
      const n = unit(cross(s.d, dv));
      const r = Math.asin(BODIES[key].radius / norm(sub(s.s, ctx.body(key, t))));
      const e1 = hitGround(s.s, add(mul(s.d, Math.cos(r)), n, Math.sin(r)), h);
      const e2 = hitGround(s.s, add(mul(s.d, Math.cos(r)), n, -Math.sin(r)), h);
      if (!e1 || !e2) return null;
      return { t, c: geo(s.point), l: geo(e1.point), r: geo(e2.point), off: norm(sub(s.point, o)) };
    };
    const walk = (dir) => {
      const out = [];
      let t = t0, step = 1000;
      for (let i = 0; i < 400; i++) {
        t += dir * step;
        const p = one(t);
        if (!p) break;
        out.push(p);
        if (p.off > reachKm) break;
      }
      return out;
    };
    const mid = one(t0);
    for (const p of [...walk(-1).reverse(), ...(mid ? [mid] : []), ...walk(1)]) {
      center.push([p.c[0], p.c[1], p.t]); left.push(p.l); right.push(p.r);
    }
    return { center, left, right };
  }

  // Largeur perpendiculaire de la bande au sol, au point le plus proche.
  function bandWidth(path, t0) {
    const i = path.center.findIndex((p) => p[2] === t0);
    if (i < 0) return null;
    const j = i + 1 < path.center.length ? i + 1 : i - 1;
    if (j < 0) return null;
    const v = (p) => geoToEcef(p[0], p[1], 0);
    const w = sub(v(path.left[i]), v(path.right[i])), t = unit(sub(v(path.center[j]), v(path.center[i])));
    return norm(add(w, t, -dot(w, t)));
  }

  /* Recherche principale.
   * opts : { tle:{line1,line2,name}, obs:{lat,lon,h(km)}, start, end (ms), radiusKm, minAlt, bodies } */
  function search(opts, onProgress) {
    const ctx = makeContext(opts.tle), { obs, start, end, radiusKm } = opts;
    const minAlt = opts.minAlt ?? 10, h = obs.h || 0, o = geoToEcef(obs.lat, obs.lon, h);
    const STEP = 5000, results = [], state = {};
    for (const k of opts.bodies) state[k] = [];
    const distAt = (k, t) => { const s = ctx.shadow(k, t, h); return s ? norm(sub(s.point, o)) : Infinity; };

    function candidate(k, t) {
      const m = minimize((x) => distAt(k, x), t - STEP, t + STEP);
      // Marge de 40 km : la demi-bande peut toucher la zone même si l'axe est dehors.
      if (!m || m.v > radiusKm + 40 || m.x < start || m.x > end) return;
      const s = ctx.shadow(k, m.x, h), g = ecefToGeo(s.point);
      const best = { lat: g.lat, lon: g.lon, h };
      const atCenter = circumstances(ctx, k, best, m.x, 5000);
      if (!atCenter || atCenter.bodyAlt < minAlt) return;
      const here = circumstances(ctx, k, obs, m.x, 30000);
      if (m.v > radiusKm && !(here && here.inside)) return;
      const path = groundPath(ctx, k, m.x, obs, Math.max(250, radiusKm * 1.6), minAlt);
      const time = Astro.MakeTime(new Date(m.x));
      results.push({
        id: `${opts.tle.norad || ctx.rec.satnum}-${k}-${Math.round(m.x / 1000)}`,
        satName: opts.tle.name, sizeM: opts.tle.sizeM || null, norad: opts.tle.norad, body: k, time: m.x,
        best, distanceKm: m.v, bearing: bearing(obs, best), widthKm: bandWidth(path, m.x),
        center: atCenter, here, path,
        moonPhase: Astro.MoonPhase(time), moonFrac: Astro.Illumination("Moon", time).phase_fraction,
        brightLimb: k === "moon" ? limbAngle(ctx, best, m.x) : 0,
        ageDays: (m.x - epochMs(ctx.rec)) / 86400000,
      });
    }

    let t = start - STEP, lastReport = 0;
    while (t <= end + STEP) {
      const s = satEcef(ctx.rec, t);
      if (!s) break; // orbite dégradée : le modèle SGP4 n'est plus valable
      const range = norm(sub(s, o)), rs = norm(s);
      const reach = Math.sqrt(Math.max(0, rs * rs - 6356 * 6356)) + radiusKm + 200;
      if (range > reach) {
        // Trop loin pour concerner l'observateur : on saute (vitesse relative < 12 km/s).
        for (const k of opts.bodies) state[k].length = 0;
        t += Math.max(STEP, (range - reach) / 12 * 1000);
      } else {
        for (const k of opts.bodies) {
          const w = state[k];
          w.push([t, distAt(k, t)]);
          if (w.length > 3) w.shift();
          if (w.length === 3 && w[1][1] < Infinity && w[1][1] <= w[0][1] && w[1][1] < w[2][1]) candidate(k, w[1][0]);
        }
        t += STEP;
      }
      if (onProgress && t - lastReport > (end - start) / 50) { lastReport = t; onProgress((t - start) / (end - start)); }
    }
    return results.sort((a, b) => a.time - b.time);
  }

  // Direction du limbe éclairé de la Lune (angle depuis le zénith, sens horaire vers la droite)
  function limbAngle(ctx, obs, t) {
    const o = geoToEcef(obs.lat, obs.lon, obs.h || 0), f = enu(obs);
    const d = unit(sub(ctx.body("moon", t), o)), s = unit(sub(ctx.body("sun", t), o));
    const x = unit(cross(d, f.u)), y = cross(x, d);
    return Math.atan2(dot(s, x), dot(s, y));
  }
  function bearing(a, b) {
    const p1 = a.lat * DEG, p2 = b.lat * DEG, dl = (b.lon - a.lon) * DEG;
    return (Math.atan2(Math.sin(dl) * Math.cos(p2), Math.cos(p1) * Math.sin(p2) - Math.sin(p1) * Math.cos(p2) * Math.cos(dl)) / DEG + 360) % 360;
  }
  const epochMs = (rec) => (rec.jdsatepoch + (rec.jdsatepochF || 0) - 2440587.5) * 86400000;

  /* Position actuelle du satellite et trace au sol (une orbite). */
  function track(tle, now) {
    const rec = sat.twoline2satrec(tle.line1, tle.line2), pts = [];
    for (let m = 0; m <= 95; m += 1) {
      const s = satEcef(rec, now + m * 60000);
      if (s) { const g = ecefToGeo(s); pts.push([g.lat, g.lon]); }
    }
    return pts;
  }
  function position(tle, now) {
    const s = satEcef(sat.twoline2satrec(tle.line1, tle.line2), now);
    return s && ecefToGeo(s);
  }

  return { search, track, position, tleEpoch: (tle) => epochMs(sat.twoline2satrec(tle.line1, tle.line2)) };
});
