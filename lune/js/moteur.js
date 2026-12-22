// Moteur de reconnaissance : trouve le disque lunaire dans une photo, puis cherche
// l'orientation, la libration et l'éclairage qui font le mieux coïncider la photo
// avec une Lune de synthèse (albédo + relief NASA). Sans dépendance, navigateur ou Node.
//
// Une « pose » : { cx, cy, r, rot, lon0, lat0, sol, miroir }
//   cx, cy, r   centre et rayon du disque, en pixels
//   rot         angle du nord lunaire, en radians, horaire depuis le haut de l'image
//   lon0, lat0  point de la Lune au centre du disque (libration), en radians
//   sol         longitude lunaire où le Soleil est au zénith, en radians
//   miroir      1 image normale, -1 image inversée (renvoi coudé, etc.)
const Moteur = (() => {
  const DEG = Math.PI / 180;
  const CARTE = { lonMin: -110, parDeg: 3.2 };

  // ---------- géométrie ----------
  function repere(p) {
    const cr = Math.cos(p.rot), sr = Math.sin(p.rot), cb = Math.cos(p.lat0), sb = Math.sin(p.lat0);
    return {
      // latitude/longitude (degrés) -> pixel ; z > 0 : face tournée vers nous
      projeter(lat, lon) {
        const f = lat * DEG, d = lon * DEG - p.lon0, cf = Math.cos(f), sf = Math.sin(f), cd = Math.cos(d);
        const x = p.miroir * cf * Math.sin(d), y = sf * cb - cf * sb * cd;
        return { x: p.cx + p.r * (x * cr + y * sr), y: p.cy - p.r * (y * cr - x * sr), z: sf * sb + cf * cb * cd };
      },
      // pixel -> latitude/longitude, ou null hors du disque
      localiser(px, py) {
        const u = (px - p.cx) / p.r, v = (p.cy - py) / p.r, q = 1 - u * u - v * v;
        if (q < 0) return null;
        const z = Math.sqrt(q), x = p.miroir * (u * cr - v * sr), y = u * sr + v * cr;
        const lon = p.lon0 + Math.atan2(x, z * cb - y * sb);
        return { lat: Math.asin(Math.max(-1, Math.min(1, y * cb + z * sb))) / DEG, lon: lon / DEG };
      },
      // sinus de la hauteur du Soleil sur l'horizon local
      soleil: (lat, lon) => Math.cos(lat * DEG) * Math.cos(lon * DEG - p.sol),
    };
  }

  // Fraction éclairée du disque et sens de la phase
  function phase(p) {
    const e = Math.atan2(Math.sin(p.sol - p.lon0), Math.cos(p.sol - p.lon0));
    return { fraction: (1 + Math.cos(e) * Math.cos(p.lat0)) / 2, croissante: e > 0, angle: e };
  }

  // ---------- outils image : { w, h, d: Float32Array } ----------
  function reduire(im, w, h) {
    if (w >= im.w && h >= im.h) return im;
    const d = new Float32Array(w * h), sx = im.w / w, sy = im.h / h;
    for (let y = 0; y < h; y++) {
      const y0 = Math.floor(y * sy), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
      for (let x = 0; x < w; x++) {
        const x0 = Math.floor(x * sx), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx));
        let s = 0;
        for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++) s += im.d[j * im.w + i];
        d[y * w + x] = s / ((y1 - y0) * (x1 - x0));
      }
    }
    return { w, h, d };
  }

  // moyenne glissante de demi-largeur k, horizontale puis verticale
  function flou(d, w, h, k, passes = 2) {
    const a = Float32Array.from(d), b = new Float32Array(d.length), col = new Float32Array(w), q = 1 / (2 * k + 1);
    for (let p = 0; p < passes; p++) {
      for (let y = 0, o = 0; y < h; y++, o += w) {
        let s = 0;
        for (let i = 0; i < k && i < w; i++) s += a[o + i];
        for (let i = 0; i < w; i++) {
          if (i + k < w) s += a[o + i + k];
          if (i > k) s -= a[o + i - k - 1];
          b[o + i] = s * q;
        }
      }
      col.fill(0);
      for (let y = 0; y < k && y < h; y++) for (let i = 0; i < w; i++) col[i] += b[y * w + i];
      for (let y = 0; y < h; y++) {
        const o = y * w, plus = y + k < h ? o + k * w : -1, moins = y > k ? o - (k + 1) * w : -1;
        for (let i = 0; i < w; i++) {
          if (plus >= 0) col[i] += b[plus + i];
          if (moins >= 0) col[i] -= b[moins + i];
          a[o + i] = col[i] * q;
        }
      }
    }
    return a;
  }

  // ---------- cartes de référence ----------
  // albedo, relief : images de même taille ; plusieurs niveaux de détail sont préparés.
  function preparerCartes(albedo, relief) {
    const niveaux = [];
    for (const f of [1, 2, 4]) {
      const w = albedo.w / f, h = albedo.h / f;
      const a = reduire(albedo, w, h).d, z = reduire(relief, w, h).d;
      const pe = new Float32Array(w * h), pn = new Float32Array(w * h);
      const metres = 1737400 * DEG * f / CARTE.parDeg, unite = 19800 / 255; // LOLA : ~19,8 km d'amplitude
      for (let y = 0; y < h; y++) {
        const cf = Math.max(0.15, Math.cos((90 - (y + 0.5) * f / CARTE.parDeg) * DEG));
        for (let x = 0; x < w; x++) {
          const i = y * w + x, g = x ? i - 1 : i, dr = x < w - 1 ? i + 1 : i, ht = y ? i - w : i, bs = y < h - 1 ? i + w : i;
          pe[i] = (z[dr] - z[g]) * unite / (2 * metres * cf);
          pn[i] = (z[ht] - z[bs]) * unite / (2 * metres);
        }
      }
      niveaux.push({ f, w, h, a, pe, pn });
    }
    return niveaux;
  }

  // ---------- détection du disque ----------
  function detecterDisque(im, hasard = alea(7)) {
    const { w, h } = im, d = flou(im.d, w, h, 1, 1), tri = Float32Array.from(d).sort();
    const fond = tri[Math.floor(tri.length * 0.02)], haut = tri[Math.floor(tri.length * 0.998)];
    if (haut - fond < 0.03) return null;
    const seuil = fond + 0.2 * (haut - fond);
    // plus grande zone lumineuse d'un seul tenant (écarte étoiles et reflets)
    const zone = new Int32Array(w * h), pile = new Int32Array(w * h);
    let meilleur = 0, taille = 0, num = 0;
    for (let s = 0; s < d.length; s++) {
      if (zone[s] || d[s] < seuil) continue;
      let n = 1, t = 0; num++; pile[0] = s; zone[s] = num;
      while (n) {
        const i = pile[--n], x = i % w; t++;
        for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
          if (j >= 0 && j < d.length && !zone[j] && d[j] >= seuil) { zone[j] = num; pile[n++] = j; }
      }
      if (t > taille) { taille = t; meilleur = num; }
    }
    if (taille < 60) return null;
    // contour, hors bords de la photo
    const bord = [];
    for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
      const i = y * w + x;
      if (zone[i] === meilleur && (zone[i - 1] !== meilleur || zone[i + 1] !== meilleur || zone[i - w] !== meilleur || zone[i + w] !== meilleur)) bord.push([x, y]);
    }
    if (bord.length < 20) return null;
    const pts = [];
    const n = Math.min(1200, bord.length);
    for (let i = 0; i < n; i++) pts.push(bord[Math.floor(i * bord.length / n)]);
    // le limbe est le cercle qui passe par le plus de points sans rien laisser dehors
    let top = null;
    const noter = (c) => {
      const tol = 0.8 + 0.005 * c.r, secteurs = new Set(); let dedans = 0, dehors = 0;
      for (const [x, y] of pts) {
        const e = Math.hypot(x - c.cx, y - c.cy) - c.r;
        if (Math.abs(e) < tol) { dedans++; secteurs.add(Math.floor(Math.atan2(y - c.cy, x - c.cx) * 36 / Math.PI)); } else if (e > 0) dehors++;
      }
      // un terminateur presque droit ressemble à un cercle géant : on exige un arc étendu
      c.arc = secteurs.size * 5;
      return dedans * Math.min(1, c.arc / 130) - 2.5 * dehors;
    };
    for (let k = 0; k < 2500; k++) {
      const c = cercle3(pts[Math.floor(hasard() * n)], pts[Math.floor(hasard() * n)], pts[Math.floor(hasard() * n)]);
      if (!c || c.r < 8 || c.r > 4 * Math.max(w, h)) continue;
      const note = noter(c);
      if (!top || note > top.note) top = { ...c, note };
    }
    if (!top || top.note <= 0 || top.arc < 45) return null; // limbe trop peu visible
    for (let k = 0; k < 4; k++) {
      const tol = 0.8 + 0.005 * top.r;
      const c = cercleMoindresCarres(pts.filter(([x, y]) => Math.abs(Math.hypot(x - top.cx, y - top.cy) - top.r) < 1.5 * tol));
      if (!c) break;
      const note = noter(c);
      if (note < top.note) break;
      top = { ...c, note };
    }
    return { cx: top.cx, cy: top.cy, r: top.r + 0.5 };
  }

  function cercle3([ax, ay], [bx, by], [cx, cy]) {
    const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if (Math.abs(d) < 1e-3) return null;
    const a = ax * ax + ay * ay, b = bx * bx + by * by, c = cx * cx + cy * cy;
    const x = (a * (by - cy) + b * (cy - ay) + c * (ay - by)) / d, y = (a * (cx - bx) + b * (ax - cx) + c * (bx - ax)) / d;
    return { cx: x, cy: y, r: Math.hypot(ax - x, ay - y) };
  }
  function cercleMoindresCarres(p) {
    const n = p.length; if (n < 5) return null;
    let mx = 0, my = 0; for (const [x, y] of p) { mx += x / n; my += y / n; }
    let uu = 0, uv = 0, vv = 0, ur = 0, vr = 0, rr = 0;
    for (const [x, y] of p) {
      const u = x - mx, v = y - my, q = u * u + v * v;
      uu += u * u; uv += u * v; vv += v * v; ur += u * q; vr += v * q; rr += q;
    }
    const d = 2 * (uu * vv - uv * uv); if (Math.abs(d) < 1e-6) return null;
    const a = (ur * vv - vr * uv) / d, b = (vr * uu - ur * uv) / d;
    return { cx: a + mx, cy: b + my, r: Math.sqrt(a * a + b * b + rr / n) };
  }
  function alea(g) { return () => (g = (g * 16807) % 2147483647) / 2147483647; }

  // ---------- comparaison photo / Lune de synthèse ----------
  function comparateur(im, cartes, N, rayon) {
    const f = Math.max(1, Math.round(1.6 * rayon / N));
    const im2 = f > 1 ? reduire(im, Math.floor(im.w / f), Math.floor(im.h / f)) : im;
    const ex = im.w / im2.w, ey = im.h / im2.h;
    const carte = cartes[N >= 120 ? 0 : N >= 80 ? 1 : 2];
    const k = Math.max(2, Math.round(N * 0.07)), n2 = N * N;
    const photo = new Float32Array(n2), synth = new Float32Array(n2), masque = new Float32Array(n2);

    // écart au voisinage : fait ressortir mers et cratères quel que soit l'éclairage
    // (limité à la zone éclairée dans les deux images, pour ne pas mesurer le terminateur)
    function detail(v, fm) {
      const o = new Float32Array(n2); let moy = 0, c = 0;
      for (let i = 0; i < n2; i++) if (masque[i]) { o[i] = v[i]; moy += v[i]; c++; }
      moy /= c || 1;
      const b = flou(o, N, N, k);
      for (let i = 0; i < n2; i++) if (masque[i]) { const m = b[i] / fm[i]; o[i] = (v[i] - m) / (m + 0.25 * moy + 1e-4); }
      return o;
    }
    function correlation(a, b) {
      let sa = 0, sb = 0, c = 0;
      for (let i = 0; i < n2; i++) if (masque[i]) { sa += a[i]; sb += b[i]; c++; }
      sa /= c; sb /= c; let ab = 0, aa = 0, bb = 0;
      for (let i = 0; i < n2; i++) if (masque[i]) { const u = a[i] - sa, v = b[i] - sb; ab += u * v; aa += u * u; bb += v * v; }
      return ab / Math.sqrt(aa * bb + 1e-12);
    }
    function rendre(p) {
      const cr = Math.cos(p.rot), sr = Math.sin(p.rot), cb = Math.cos(p.lat0), sb = Math.sin(p.lat0);
      let c = 0;
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const o = j * N + i, u = (i + 0.5) / N * 2 - 1, v = 1 - (j + 0.5) / N * 2, q = 1 - u * u - v * v;
        masque[o] = 0; photo[o] = 0; synth[o] = 0;
        if (q < 0.03) continue;
        const px = (p.cx + p.r * u + 0.5) / ex - 0.5, py = (p.cy - p.r * v + 0.5) / ey - 0.5, x0 = Math.floor(px), y0 = Math.floor(py);
        if (x0 < 0 || y0 < 0 || x0 >= im2.w - 1 || y0 >= im2.h - 1) continue;
        const ax = px - x0, ay = py - y0, t = y0 * im2.w + x0, D = im2.d;
        photo[o] = (D[t] * (1 - ax) + D[t + 1] * ax) * (1 - ay) + (D[t + im2.w] * (1 - ax) + D[t + im2.w + 1] * ax) * ay;
        masque[o] = 1; c++;
        const z = Math.sqrt(q), x = p.miroir * (u * cr - v * sr), y = u * sr + v * cr;
        const sf = Math.max(-1, Math.min(1, y * cb + z * sb)), cf = Math.sqrt(1 - sf * sf), lon = p.lon0 + Math.atan2(x, z * cb - y * sb);
        const mx = Math.floor((lon / DEG - CARTE.lonMin) * CARTE.parDeg / carte.f), my = Math.min(carte.h - 1, Math.floor((90 - Math.asin(sf) / DEG) * CARTE.parDeg / carte.f));
        if (mx < 0 || mx >= carte.w) { masque[o] = 0; c--; continue; }
        const m = my * carte.w + mx, cl = Math.cos(lon - p.sol);
        const plat = cf * cl, mu0 = plat - carte.pe[m] * Math.sin(p.sol - lon) + carte.pn[m] * sf * cl;
        // loi de Lommel-Seeliger, puis courbe tonale usuelle des photos
        if (plat > -0.03 && mu0 > 0) synth[o] = Math.sqrt(carte.a[m] * mu0 / (mu0 + z) * 2);
      }
      return c;
    }
    function noter(p) {
      if (rendre(p) < n2 * 0.08) return -1;
      const global = correlation(photo, synth);
      if (global < 0.3) return 0.4 * global - 0.5; // éclairage incompatible : inutile d'aller plus loin
      let haut = 0, c = 0;
      for (let i = 0; i < n2; i++) if (photo[i] > haut) haut = photo[i];
      for (let i = 0; i < n2; i++) if (masque[i] && photo[i] > 0.22 * haut && synth[i] > 0.12) c++; else masque[i] = 0;
      if (c < 40) return 0.4 * global - 0.5;
      const fm = flou(masque, N, N, k);
      const s = 0.4 * global + 0.6 * correlation(detail(photo, fm), detail(synth, fm));
      const exces = (a, max) => Math.max(0, Math.abs(a) / DEG - max);
      return s - 0.02 * (exces(p.lon0, 8) + exces(p.lat0, 7)) - 0.0002 * ((p.lon0 / DEG) ** 2 + (p.lat0 / DEG) ** 2) - (p.miroir < 0 ? 0.015 : 0);
    }
    return { noter };
  }

  // Nelder-Mead : recherche locale du maximum
  function optimiser(f, x0, pas, iter) {
    const n = x0.length;
    let s = [{ x: x0, v: f(x0) }];
    for (let i = 0; i < n; i++) { const x = x0.slice(); x[i] += pas[i]; s.push({ x, v: f(x) }); }
    const tri = () => s.sort((a, b) => b.v - a.v); tri();
    for (let k = 0; k < iter; k++) {
      const c = new Array(n).fill(0), pire = s[n];
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) c[j] += s[i].x[j] / n;
      const essai = (t) => { const x = c.map((q, j) => q + t * (pire.x[j] - q)); return { x, v: f(x) }; };
      const r = essai(-1);
      if (r.v > s[0].v) { const e = essai(-2); s[n] = e.v > r.v ? e : r; }
      else if (r.v > s[n - 1].v) s[n] = r;
      else {
        const e = essai(r.v > pire.v ? -0.5 : 0.5);
        if (e.v > Math.max(r.v, pire.v)) s[n] = e;
        else for (let i = 1; i <= n; i++) { const x = s[i].x.map((q, j) => (q + s[0].x[j]) / 2); s[i] = { x, v: f(x) }; }
      }
      tri();
      if (s[0].v - s[n].v < 1e-6) break;
    }
    return s[0];
  }

  const norm = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  const ecart = (a, b) => Math.abs(norm(a - b));

  // Affine une pose (tous paramètres sauf miroir)
  function affiner(comp, p, iter, ampleur = 1) {
    const u = 0.02 * p.r;
    const vers = (x) => ({ ...p, rot: x[0], lon0: x[1], lat0: x[2], sol: x[3], cx: p.cx + x[4] * u, cy: p.cy + x[5] * u, r: p.r * (1 + 0.02 * x[6]) });
    // l'échelle ne doit pas s'éloigner du limbe mesuré
    const f = (x) => comp.noter(vers(x)) - 0.004 * (x[4] ** 2 + x[5] ** 2 + x[6] ** 2);
    const m = optimiser(f, [p.rot, p.lon0, p.lat0, p.sol, 0, 0, 0], [6, 4, 4, 8].map((a) => a * DEG * ampleur).concat([0.5, 0.5, 0.5].map((a) => a * ampleur)), iter);
    const q = vers(m.x);
    return { ...q, rot: norm(q.rot), sol: norm(q.sol), note: m.v };
  }

  // Analyse complète. disque : cercle imposé (réglage manuel) ou null.
  // Renvoie les poses possibles, de la plus à la moins vraisemblable.
  async function analyser(im, cartes, { disque = null, avance = () => {}, pause = async () => {} } = {}) {
    const f = Math.max(1, Math.max(im.w, im.h) / 1000);
    const petit = f > 1 ? reduire(im, Math.round(im.w / f), Math.round(im.h / f)) : im;
    const e = im.w / petit.w;
    const d = disque ? { cx: disque.cx / e, cy: disque.cy / e, r: disque.r / e } : detecterDisque(petit);
    if (!d) return [];
    avance(0.05, d); await pause();
    // 1. balayage large : 36 orientations x 17 éclairages x image normale ou inversée
    const c1 = comparateur(petit, cartes, 56, d.r), essais = [];
    for (let i = 0; i < 36; i++) {
      for (const miroir of [1, -1]) for (let s = -160; s <= 160; s += 20) {
        const p = { ...d, rot: norm(i * 10 * DEG), lon0: 0, lat0: 0, sol: s * DEG, miroir };
        essais.push({ ...p, note: c1.noter(p) });
      }
      avance(0.05 + 0.4 * (i + 1) / 36); await pause();
    }
    // 2. affinage des meilleures orientations distinctes
    const distinctes = (l, n, a) => l.sort((x, y) => y.note - x.note).reduce((g, p) =>
      (g.length < n && !g.some((q) => q.miroir === p.miroir && ecart(q.rot, p.rot) < a * DEG) ? g.concat(p) : g), []);
    const pistes = distinctes(essais, 8, 14), l2 = [];
    for (const p of pistes) { l2.push(affiner(c1, p, 90)); avance(0.45 + 0.3 * l2.length / pistes.length); await pause(); }
    // 3. les pistes encore plausibles sont départagées à résolution moyenne
    const l3 = distinctes(l2, 4, 14), c2 = comparateur(petit, cartes, 96, d.r), haute = l3[0].note;
    for (let i = 0; i < l3.length; i++) {
      if (l3[i].note > haute - 0.12) l3[i] = affiner(c2, l3[i], 90, 0.6);
      avance(0.75 + 0.15 * (i + 1) / l3.length); await pause();
    }
    l3.sort((x, y) => y.note - x.note);
    // 4. réglage fin de la meilleure
    l3[0] = affiner(comparateur(petit, cartes, 160, d.r), l3[0], 110, 0.3);
    avance(1); await pause();
    return l3.map((p) => ({ ...p, cx: (p.cx + 0.5) * e - 0.5, cy: (p.cy + 0.5) * e - 0.5, r: p.r * e }));
  }

  // Image de synthèse N x N (exemple de démonstration)
  function simuler(cartes, N, p) {
    const c = cartes[0], R = repere(p), o = new Float32Array(N * N);
    const lire = (t, x, y) => { // interpolation bilinéaire
      const i = Math.max(0, Math.min(c.w - 2, Math.floor(x))), j = Math.max(0, Math.min(c.h - 2, Math.floor(y))), a = x - i, b = y - j, k = j * c.w + i;
      return (t[k] * (1 - a) + t[k + 1] * a) * (1 - b) + (t[k + c.w] * (1 - a) + t[k + c.w + 1] * a) * b;
    };
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const l = R.localiser(x, y); if (!l) continue;
      const mx = (l.lon - CARTE.lonMin) * CARTE.parDeg - 0.5, my = (90 - l.lat) * CARTE.parDeg - 0.5, d = l.lon * DEG - p.sol;
      const mu0 = R.soleil(l.lat, l.lon) + lire(c.pe, mx, my) * Math.sin(d) + lire(c.pn, mx, my) * Math.sin(l.lat * DEG) * Math.cos(d);
      const z = Math.sqrt(Math.max(0, 1 - ((x - p.cx) ** 2 + (y - p.cy) ** 2) / p.r ** 2));
      if (mu0 > 0) o[y * N + x] = 1.15 * Math.sqrt(lire(c.a, mx, my) * mu0 / (mu0 + z) * 2);
    }
    return o;
  }

  return { DEG, simuler, repere, phase, preparerCartes, detecterDisque, analyser, norm, ecart };
})();
if (typeof module !== "undefined") module.exports = Moteur;
