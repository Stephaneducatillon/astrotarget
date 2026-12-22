// Mise en page des annotations : calcule une liste de tracés simples, dessinés ensuite
// à l'identique sur un canevas (écran, PNG) ou dans un PDF vectoriel.
const Annotation = (() => {
  const COULEURS = { M: "#a9d6ff", H: "#ffd166", C: "#ffffff", R: "#c9e8b4", mH: "#ff6a5c", mR: "#45e0c0", mX: "#c4c8d0", N: "#ff6a5c", card: "#ffffff" };
  const GENRES = { H: "Équipage", R: "Atterrissage automatique", X: "Impact ou perte" };
  const CELEBRES = new Set("Tycho,Copernicus,Kepler,Aristarchus,Plato,Archimedes,Clavius,Ptolemaeus,Alphonsus,Arzachel,Theophilus,Cyrillus,Catharina,Langrenus,Petavius,Gassendi,Grimaldi,Eratosthenes,Aristoteles,Eudoxus,Posidonius,Proclus,Manilius,Menelaus,Autolycus,Aristillus,Endymion,Atlas,Hercules,Cleomedes,Maginus,Longomontanus,Schickard,Bullialdus,Fracastorius,Cassini,Reinhold,Timocharis,Hipparchus,Albategnius,Furnerius,Stevinus,Messier,Reiner,Herodotus,Macrobius,Taruntius,Byrgius,Pythagoras".split(","));
  const nomDe = (f, fr) => (fr && f[1]) || f[0];

  // pose : voir moteur.js ; vue : { k, ox, oy } pixel photo -> sortie ; w, h : taille de sortie
  // o : options ; police : taille de base ; mesurer(texte, taille, gras) -> largeur
  function composer({ pose, vue, w, h, o, police, mesurer, photo, cible = null }) {
    const P = { ...pose, cx: pose.cx * vue.k + vue.ox, cy: pose.cy * vue.k + vue.oy, r: pose.r * vue.k };
    const R = Moteur.repere(P), tr = [], pris = [], liste = { formations: [], missions: [] };
    const dansVue = (x, y, m = 0) => x > -m && y > -m && x < w + m && y < h + m;
    const surPhoto = (p) => p.x >= vue.ox && p.y >= vue.oy && p.x <= vue.ox + photo.width * vue.k && p.y <= vue.oy + photo.height * vue.k;
    const libre = (a) => a[0] >= 1 && a[1] >= 1 && a[2] <= w - 1 && a[3] <= h - 1 && !pris.some((b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]);
    const texte = (x, y, txt, taille, coul, x2 = {}) => tr.push({ t: "texte", x, y, txt, taille, coul, alpha: 1, ...x2 });
    const cercle = (lat, lon, km, n = 40) => {
      const a = km / 2 / 1737.4, sf = Math.sin(lat * Moteur.DEG), cf = Math.cos(lat * Moteur.DEG), pts = [];
      for (let i = 0; i <= n; i++) {
        const b = i / n * 2 * Math.PI, s = sf * Math.cos(a) + cf * Math.sin(a) * Math.cos(b);
        const p = R.projeter(Math.asin(s) / Moteur.DEG, lon + Math.atan2(Math.sin(b) * Math.sin(a) * cf, Math.cos(a) - sf * s) / Moteur.DEG);
        if (p.z < 0) return null;
        pts.push([p.x, p.y]);
      }
      return pts;
    };

    // --- grille
    if (o.grille) {
      const ligne = (f) => { let seg = []; for (let i = 0; i <= 90; i++) { const p = R.projeter(...f(i / 90)); if (p.z > 0) seg.push([p.x, p.y]); else if (seg.length) { tr.push({ t: "ligne", pts: seg, coul: "#ffffff", ep: 0.6, alpha: 0.35 }); seg = []; } } if (seg.length > 1) tr.push({ t: "ligne", pts: seg, coul: "#ffffff", ep: 0.6, alpha: 0.35 }); };
      for (let l = -75; l <= 75; l += 15) ligne((t) => [l, -100 + 200 * t]);
      for (let l = -90; l <= 90; l += 15) ligne((t) => [-88 + 176 * t, l]);
    }

    // --- points cardinaux (est lunaire du côté de la Mer des Crises)
    if (o.cardinaux) {
      const s = Math.sin(P.rot), c = Math.cos(P.rot), m = P.miroir, t = police * 1.9;
      const dirs = [["N", s, -c], ["S", -s, c], ["E", m * c, m * s], [o.fr ? "O" : "W", -m * c, -m * s]];
      const tous = dirs.every(([, x, y]) => { const d = P.r + t * 0.95; return dansVue(P.cx + x * d, P.cy + y * d, -t * 0.6); });
      if (tous) for (const [l, x, y] of dirs) {
        const d = P.r + t * 0.95, px = P.cx + x * d, py = P.cy + y * d;
        tr.push({ t: "ligne", pts: [[P.cx + x * (P.r - t * 0.25), P.cy + y * (P.r - t * 0.25)], [P.cx + x * (P.r + t * 0.3), P.cy + y * (P.r + t * 0.3)]], coul: l === "N" ? COULEURS.N : COULEURS.card, ep: 2, alpha: 1 });
        texte(px, py, l, t, l === "N" ? COULEURS.N : COULEURS.card, { gras: true });
        pris.push([px - t * 0.55, py - t * 0.55, px + t * 0.55, py + t * 0.55]);
      } else { // le bord sort du cadre : rose des vents dans un coin
        const q = t * 1.5, x0 = q + t, y0 = q + t;
        for (const [l, x, y] of dirs) {
          const coul = l === "N" ? COULEURS.N : COULEURS.card;
          tr.push({ t: "ligne", pts: [[x0, y0], [x0 + x * q * 0.62, y0 + y * q * 0.62]], coul, ep: 2, alpha: 1 });
          texte(x0 + x * q, y0 + y * q, l, t * 0.85, coul, { gras: true });
        }
        pris.push([x0 - q - t / 2, y0 - q - t / 2, x0 + q + t / 2, y0 + q + t / 2]);
      }
    }

    // place une étiquette autour d'un point ; renvoie vrai si elle tient
    function etiqueter(x, y, ecart, txt, taille, coul, x2, loin) {
      const l = mesurer(txt, taille, x2.gras), hh = taille * 0.62;
      for (const d of loin ? [ecart, ecart + taille * 1.4, ecart + taille * 3] : [ecart]) {
        for (const [a, b] of [[1, 0], [-1, 0], [0, -1], [0, 1], [0.75, -0.75], [0.75, 0.75], [-0.75, -0.75], [-0.75, 0.75]]) {
          const px = x + a * d + Math.sign(a) * l / 2, py = y + b * d + Math.sign(b) * hh, r = [px - l / 2 - 2, py - hh, px + l / 2 + 2, py + hh];
          if (!libre(r)) continue;
          pris.push(r);
          if (d > ecart) tr.push({ t: "ligne", pts: [[x + a * ecart, y + b * ecart], [x + a * d, y + b * d]], coul, ep: 0.8, alpha: 0.8 });
          texte(px, py, txt, taille, coul, x2);
          return true;
        }
      }
      return false;
    }

    // --- missions : le repère est toujours tracé
    const genres = { H: o.equipage, R: o.robots, X: o.impacts };
    const mis = MISSIONS.filter((m) => genres[m.genre]).map((m) => ({ m, p: R.projeter(m.lat, m.lon) }))
      .filter(({ p }) => p.z > 0.02 && dansVue(p.x, p.y) && surPhoto(p)).sort((a, b) => "HRX".indexOf(a.m.genre) - "HRX".indexOf(b.m.genre));
    const rm = police * 0.36;
    for (const { p } of mis) pris.push([p.x - rm, p.y - rm, p.x + rm, p.y + rm]);
    for (const { m, p } of mis) {
      const jour = R.soleil(m.lat, m.lon) > 0, coul = COULEURS["m" + m.genre], alpha = jour ? 1 : 0.7;
      tr.push({ t: m.genre === "X" ? "croix" : "losange", x: p.x, y: p.y, r: rm * (m.genre === "H" ? 1.3 : 1), coul, alpha });
      etiqueter(p.x, p.y, rm * 1.6, m.nom, police * (m.genre === "H" ? 1.08 : 0.92), coul, { gras: true, alpha }, true);
      liste.missions.push({ ...m, jour });
    }

    // --- formations, des plus marquantes aux plus petites
    const kmPx = P.r / 1737.4, seuil = police * (3.4 - 2.9 * o.densite), actif = { M: o.mers, H: o.monts, C: o.crateres, R: o.reliefs };
    const rang = (f) => ({ M: 1e5, H: 3e4 }[f[2]] || (f[2] === "C" && CELEBRES.has(f[0]) ? 1e4 : 0)) + f[5];
    const cand = [];
    for (const f of FORMATIONS) {
      const px = f[5] * kmPx * (f[2] === "M" ? 1.3 : f[2] === "H" ? 0.6 : f[2] === "R" ? 0.45 : CELEBRES.has(f[0]) ? 3.6 : 1);
      if (!actif[f[2]] || px < seuil) continue;
      const p = R.projeter(f[3], f[4]);
      if (p.z < 0.1 || !dansVue(p.x, p.y, 20) || !surPhoto(p) || (!o.nuit && R.soleil(f[3], f[4]) < 0.01)) continue;
      cand.push({ f, p, r: rang(f) });
    }
    cand.sort((a, b) => b.r - a.r);
    for (const { f, p } of cand) {
      const nom = nomDe(f, o.fr), g = f[2]; let ok = false;
      if (g === "M") {
        const t = police * Math.max(1, Math.min(1.7, 0.8 + f[5] / 900)), mots = nom.split(" ");
        // nom long : sur deux lignes, « Mer de la / Tranquillité »
        const lignes = mots.length > 2 || nom.length > 13 ? [mots.slice(0, -1).join(" "), mots[mots.length - 1]] : [nom];
        const l = Math.max(...lignes.map((s) => mesurer(s, t, false))), H = t * 1.12 * lignes.length;
        // au centre si possible, sinon plus loin mais toujours à l'intérieur de la mer
        const e = f[5] * kmPx * 0.13, tour = [1, 2].flatMap((n) => [0, 2, 4, 6, 1, 3, 5, 7].map((a) => [Math.cos(a * Math.PI / 4) * e * n, Math.sin(a * Math.PI / 4) * e * n]));
        for (const [dx, dy] of [[0, 0], [0, -t], [0, t], ...tour]) {
          const x = p.x + dx, y = p.y + dy, r = [x - l / 2 - 2, y - H / 2, x + l / 2 + 2, y + H / 2];
          if (!libre(r)) continue;
          pris.push(r); ok = true;
          lignes.forEach((s, i) => texte(x, y + (i - (lignes.length - 1) / 2) * t * 1.12, s, t, COULEURS.M, { ital: true }));
          break;
        }
      } else if (g === "C") {
        const c = cercle(f[3], f[4], f[5]), rx = Math.max(2, f[5] * kmPx / 2 * Math.max(0.35, p.z));
        ok = etiqueter(p.x, p.y, rx + 2, nom, police * (CELEBRES.has(f[0]) ? 1 : 0.86), COULEURS.C, {}, false);
        if (ok && c) tr.push({ t: "ligne", pts: c, coul: COULEURS.C, ep: 0.8, alpha: 0.55 });
      } else {
        ok = etiqueter(p.x, p.y, 1, nom, police * 0.9, COULEURS[g], { ital: g === "R" }, false);
      }
      if (ok) liste.formations.push(f);
    }

    if (cible) {
      const p = R.projeter(cible.lat, cible.lon);
      if (p.z > 0) tr.push({ t: "cercle", x: p.x, y: p.y, r: Math.max(12, (cible.km || 0) * kmPx / 2 + 6), coul: "#ffe14d", ep: 2.5, alpha: 1 });
    }
    // les textes passent au-dessus des tracés
    return { traces: tr.filter((a) => a.t !== "texte").concat(tr.filter((a) => a.t === "texte")), liste };
  }

  const fonte = (t, gras, ital) => `${ital ? "italic " : ""}${gras ? "bold " : ""}${t}px Helvetica, Arial, sans-serif`;
  function mesureur(ctx) { return (s, t, gras) => { ctx.font = fonte(t, gras); return ctx.measureText(s).width; }; }

  function dessiner(ctx, traces) {
    ctx.save(); ctx.lineJoin = ctx.lineCap = "round"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const a of traces) {
      ctx.globalAlpha = a.alpha; ctx.strokeStyle = ctx.fillStyle = a.coul; ctx.lineWidth = a.ep || 1;
      if (a.t === "ligne") { ctx.beginPath(); a.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.stroke(); }
      else if (a.t === "cercle") { ctx.beginPath(); ctx.arc(a.x, a.y, a.r, 0, 7); ctx.stroke(); }
      else if (a.t === "losange") { ctx.beginPath(); ctx.moveTo(a.x, a.y - a.r); ctx.lineTo(a.x + a.r, a.y); ctx.lineTo(a.x, a.y + a.r); ctx.lineTo(a.x - a.r, a.y); ctx.closePath(); ctx.fill(); ctx.strokeStyle = "#000"; ctx.lineWidth = a.r * 0.25; ctx.stroke(); }
      else if (a.t === "croix") { const q = a.r * 0.75; for (const [c, e] of [["#000", 0.95], [a.coul, 0.45]]) { ctx.strokeStyle = c; ctx.lineWidth = a.r * e; ctx.beginPath(); ctx.moveTo(a.x - q, a.y - q); ctx.lineTo(a.x + q, a.y + q); ctx.moveTo(a.x + q, a.y - q); ctx.lineTo(a.x - q, a.y + q); ctx.stroke(); } }
      else { ctx.font = fonte(a.taille, a.gras, a.ital); ctx.strokeStyle = "rgba(0,0,0,.8)"; ctx.lineWidth = a.taille * 0.24; ctx.strokeText(a.txt, a.x, a.y); ctx.fillText(a.txt, a.x, a.y); }
    }
    ctx.restore();
  }

  return { composer, dessiner, mesureur, nomDe, COULEURS, GENRES };
})();
