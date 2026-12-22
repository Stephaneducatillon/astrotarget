// Calculs astronomiques. Vecteurs = [x, y, z], matrices 3×3 = 9 nombres, ligne par ligne.
// Repère de base : équatorial J2000. Repère local : x = est, y = nord, z = zénith.
const Astro = (() => {
  const RAD = Math.PI / 180;
  const sin = d => Math.sin(d * RAD), cos = d => Math.cos(d * RAD);
  const mod360 = x => ((x % 360) + 360) % 360;
  const jours = ms => ms / 86400000 - 10957.5;            // jours UT depuis J2000
  const siecles = ms => (jours(ms) + 69 / 86400) / 36525; // siècles TT depuis J2000

  const vec = (ra, dec) => [cos(dec) * cos(ra), cos(dec) * sin(ra), sin(dec)];
  const mulV = (m, v) => [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
  const mul = (a, b) => {
    const r = [];
    for (let i = 0; i < 9; i += 3) for (let j = 0; j < 3; j++)
      r.push(a[i] * b[j] + a[i + 1] * b[j + 3] + a[i + 2] * b[j + 6]);
    return r;
  };
  const transp = m => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norme = v => Math.hypot(v[0], v[1], v[2]);
  const unit = v => { const n = norme(v) || 1; return [v[0] / n, v[1] / n, v[2] / n]; };

  // Précession J2000 → équinoxe de la date (UAI 1976)
  function precession(T) {
    const z1 = (2306.2181 * T + 0.30188 * T * T) / 3600;
    const z2 = (2306.2181 * T + 1.09468 * T * T) / 3600;
    const th = (2004.3109 * T - 0.42665 * T * T) / 3600;
    const a = cos(z1), b = sin(z1), c = cos(z2), d = sin(z2), e = cos(th), f = sin(th);
    return [
      a * e * c - b * d, -b * e * c - a * d, -f * c,
      a * e * d + b * c, -b * e * d + a * c, -f * d,
      a * f, -b * f, e];
  }

  // Matrice J2000 → horizon local
  function versHorizon(ms, lat, lon) {
    const ts = 280.46061837 + 360.98564736629 * jours(ms) + lon;
    const c = cos(ts), s = sin(ts), cl = cos(lat), sl = sin(lat);
    return mul([-s, c, 0, -sl * c, -sl * s, cl, cl * c, cl * s, sl], precession(siecles(ms)));
  }

  // Éléments képlériens moyens (JPL, valables 1800–2050) : a, e, I, L, ϖ, Ω puis variations par siècle
  const ELEMENTS = {
    Mercure: [0.38709927, 0.20563593, 7.00497902, 252.2503235, 77.45779628, 48.33076593, 0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081],
    'Vénus': [0.72333566, 0.00677672, 3.39467605, 181.9790995, 131.60246718, 76.67984255, 0.0000039, -0.00004107, -0.0007889, 58517.81538729, 0.00268329, -0.27769418],
    Terre: [1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0, 0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0],
    Mars: [1.52371034, 0.0933941, 1.84969142, -4.55343205, -23.94362959, 49.55953891, 0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343],
    Jupiter: [5.202887, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909, -0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106],
    Saturne: [9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448, -0.0012506, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794],
    Uranus: [19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.9542763, 74.01692503, -0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589],
    Neptune: [30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574, 0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664],
  };
  const EPS0 = 23.43928;
  const eclVersEqu = (v, eps) => [v[0], v[1] * cos(eps) - v[2] * sin(eps), v[1] * sin(eps) + v[2] * cos(eps)];

  function heliocentrique(nom, T) {
    const q = ELEMENTS[nom], [a, e, I, L, w, O] = q.slice(0, 6).map((x, i) => x + q[i + 6] * T);
    const M = mod360(L - w) * RAD;
    let E = M;
    for (let i = 0; i < 8; i++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
    const x = a * (Math.cos(E) - e), y = a * Math.sqrt(1 - e * e) * Math.sin(E), p = w - O;
    return [
      x * (cos(p) * cos(O) - sin(p) * sin(O) * cos(I)) - y * (sin(p) * cos(O) + cos(p) * sin(O) * cos(I)),
      x * (cos(p) * sin(O) + sin(p) * cos(O) * cos(I)) - y * (sin(p) * sin(O) - cos(p) * cos(O) * cos(I)),
      x * sin(p) * sin(I) + y * cos(p) * sin(I)];
  }

  function magnitude(nom, r, d, R, versTerre) {
    const c = Math.max(-1, Math.min(1, (r * r + d * d - R * R) / (2 * r * d)));
    const i = Math.acos(c) / RAD, m = 5 * Math.log10(r * d);
    switch (nom) {
      case 'Mercure': return -0.42 + m + 0.038 * i - 0.000273 * i * i + 0.000002 * i ** 3;
      case 'Vénus': return -4.4 + m + 0.0009 * i + 0.000239 * i * i - 0.00000065 * i ** 3;
      case 'Mars': return -1.52 + m + 0.016 * i;
      case 'Jupiter': return -9.4 + m + 0.005 * i;
      case 'Saturne': { // éclat des anneaux selon leur inclinaison
        const B = Math.abs(dot(vec(40.589, 83.537), versTerre));
        return -8.88 + m + 0.044 * i - 2.6 * B + 1.25 * B * B;
      }
      case 'Uranus': return -7.19 + m;
      default: return -6.87 + m;
    }
  }

  function lune(T) {
    const D = 297.8501921 + 445267.1114034 * T, M = 357.5291092 + 35999.0502909 * T;
    const A = 134.9633964 + 477198.8675055 * T, F = 93.272095 + 483202.0175233 * T;
    const lon = 218.3164477 + 481267.88123421 * T
      + 6.2888 * sin(A) + 1.274 * sin(2 * D - A) + 0.6583 * sin(2 * D) + 0.2136 * sin(2 * A)
      - 0.1851 * sin(M) - 0.1143 * sin(2 * F) + 0.0588 * sin(2 * D - 2 * A) + 0.0571 * sin(2 * D - M - A)
      + 0.0533 * sin(2 * D + A) + 0.0458 * sin(2 * D - M) - 0.0409 * sin(M - A) - 0.0347 * sin(D)
      - 0.0304 * sin(M + A) + 0.0153 * sin(2 * D - 2 * F) - 0.0125 * sin(A + 2 * F) + 0.011 * sin(A - 2 * F);
    const lat = 5.1281 * sin(F) + 0.2806 * sin(A + F) + 0.2777 * sin(A - F) + 0.1732 * sin(2 * D - F)
      + 0.0554 * sin(2 * D - A + F) + 0.0463 * sin(2 * D - A - F) + 0.0326 * sin(2 * D + F)
      + 0.0172 * sin(2 * A + F) + 0.0093 * sin(2 * D + A - F) + 0.0088 * sin(2 * A - F);
    const dist = 385000.56 - 20905.4 * cos(A) - 3699.1 * cos(2 * D - A) - 2956 * cos(2 * D) - 569.9 * cos(2 * A)
      + 48.9 * cos(M) - 246.2 * cos(2 * D - 2 * A) - 152.1 * cos(2 * D - M - A) - 170.7 * cos(2 * D + A);
    const date = eclVersEqu(vec(lon, lat), EPS0 - 0.0130042 * T);
    return { v: mulV(transp(precession(T)), date), dist };
  }

  // Positions géocentriques J2000 du Soleil, de la Lune et des planètes
  function corps(ms) {
    const T = siecles(ms), terre = heliocentrique('Terre', T), R = norme(terre), out = {};
    const vs = eclVersEqu(unit(terre.map(x => -x)), EPS0);
    out.Soleil = { v: vs, mag: -26.7, ua: R };
    const l = lune(T), elong = Math.acos(Math.max(-1, Math.min(1, dot(l.v, vs)))) / RAD, i = 180 - elong;
    out.Lune = { v: l.v, km: l.dist, phase: (1 - cos(elong)) / 2, mag: -12.7 + 0.026 * i + 4e-9 * i ** 4 };
    for (const nom in ELEMENTS) if (nom !== 'Terre') {
      let p, g, d = 0;
      for (let k = 0; k < 2; k++) { // seconde passe : temps de trajet de la lumière
        p = heliocentrique(nom, T - d * 0.0057755 / 36525);
        g = p.map((x, j) => x - terre[j]); d = norme(g);
      }
      const v = eclVersEqu(unit(g), EPS0);
      out[nom] = { v, ua: d, mag: magnitude(nom, norme(p), d, R, v) };
    }
    return out;
  }

  // Direction locale ; la parallaxe ne compte que pour la Lune
  function local(mat, v, km) {
    const h = mulV(mat, v);
    if (km) { h[2] -= 6371 / km; return unit(h); }
    return h;
  }
  const altAz = h => ({ alt: Math.asin(Math.max(-1, Math.min(1, h[2]))) / RAD, az: mod360(Math.atan2(h[0], h[1]) / RAD) });
  const direction = (az, alt) => [cos(alt) * sin(az), cos(alt) * cos(az), sin(alt)];

  // Orientation du téléphone (angles W3C) → axes de l'écran dans le repère local
  function axesTelephone(alpha, beta, gamma, ecran) {
    const cA = cos(alpha), sA = sin(alpha), cB = cos(beta), sB = sin(beta), cG = cos(gamma), sG = sin(gamma);
    const X = [cA * cG - sA * sB * sG, sA * cG + cA * sB * sG, -cB * sG];
    const Y = [-sA * cB, cA * cB, sB];
    const Z = [cA * sG + sA * sB * cG, sA * sG - cA * sB * cG, cB * cG];
    const c = cos(ecran), s = sin(ecran);
    return {
      droite: X.map((x, i) => x * c - Y[i] * s),
      haut: X.map((x, i) => x * s + Y[i] * c),
      avant: Z.map(x => -x),
      cap: mod360(Math.atan2(Y[0], Y[1]) / RAD),   // cap du bord supérieur
      fiable: cB > 0.45 && Z[2] > 0.2,             // assez à plat pour que la boussole ait un sens
    };
  }
  // Tourne une direction de d degrés vers l'est autour du zénith
  const pivoter = (v, d) => [v[0] * cos(d) + v[1] * sin(d), -v[0] * sin(d) + v[1] * cos(d), v[2]];

  // Déclinaison magnétique par interpolation dans la grille WMM
  function declinaison(grille, lat, lon) {
    const y = Math.max(0, Math.min(15.999, (lat + 80) / 10)), x = Math.max(0, Math.min(35.999, (mod360(lon + 180)) / 10));
    const i = Math.floor(y), j = Math.floor(x), fy = y - i, fx = x - j;
    const pts = [[i, j, (1 - fy) * (1 - fx)], [i, j + 1, (1 - fy) * fx], [i + 1, j, fy * (1 - fx)], [i + 1, j + 1, fy * fx]];
    let s = 0, c = 0; // moyenne d'angles, pour franchir ±180° sans erreur
    for (const [a, b, p] of pts) { s += p * sin(grille[a][b]); c += p * cos(grille[a][b]); }
    return Math.atan2(s, c) / RAD;
  }

  return { RAD, sin, cos, mod360, vec, mul, mulV, transp, dot, unit, versHorizon, corps, local, altAz, direction, axesTelephone, pivoter, declinaison };
})();
if (typeof module !== 'undefined') module.exports = Astro;
