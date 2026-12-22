// Export PDF (photo + annotations vectorielles + listes) et PNG.
const Export = (() => {
  // cadre carré autour du disque, réduit à la photo quand la Lune en déborde
  function cadre(pose, w, h) {
    const m = pose.r * 1.17, c = { x0: pose.cx - m, y0: pose.cy - m, x1: pose.cx + m, y1: pose.cy + m };
    const deborde = pose.cx - pose.r < -0.02 * w || pose.cy - pose.r < -0.02 * h || pose.cx + pose.r > 1.02 * w || pose.cy + pose.r > 1.02 * h;
    return deborde ? { x0: Math.max(0, c.x0), y0: Math.max(0, c.y0), x1: Math.min(w, c.x1), y1: Math.min(h, c.y1) } : c;
  }
  function decouper(photo, c, max) {
    const l = c.x1 - c.x0, h = c.y1 - c.y0, k = Math.min(max / Math.max(l, h), 3), cv = document.createElement("canvas");
    cv.width = Math.round(l * k); cv.height = Math.round(h * k);
    const x = cv.getContext("2d"); x.fillStyle = "#000"; x.fillRect(0, 0, cv.width, cv.height); x.imageSmoothingQuality = "high";
    x.drawImage(photo, -c.x0 * k, -c.y0 * k, photo.width * k, photo.height * k);
    return { cv, k };
  }

  function png({ photo, pose, o }) {
    const c = cadre(pose, photo.width, photo.height), { cv, k } = decouper(photo, c, 3000), ctx = cv.getContext("2d");
    const { traces } = Annotation.composer({ pose, photo, vue: { k, ox: -c.x0 * k, oy: -c.y0 * k }, w: cv.width, h: cv.height, o, police: Math.max(cv.width, cv.height) / 95 * o.taille, mesurer: Annotation.mesureur(ctx) });
    Annotation.dessiner(ctx, traces);
    return new Promise((ok) => cv.toBlob(ok, "image/png"));
  }

  // Les polices intégrées au PDF ne couvrent que l'Europe de l'Ouest : « Anděl » -> « Andel »
  const latin = (s) => s.replace(/[’]/g, "'").replace(/[^\x20-\x7e\xa0-\xffŒœ–—]/g, (c) => c.normalize("NFD").replace(/[^\x20-\x7e]/g, "") || "?");
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

  function pdf({ photo, pose, o, nom, titre }) {
    const doc = new jspdf.jsPDF({ unit: "pt", format: "a4", compress: true });
    const L = doc.internal.pageSize.getWidth(), H = doc.internal.pageSize.getHeight(), M = 34;
    doc.setProperties({ title: latin(titre) });
    const ecrire = (s, x, y, t, coul = "#16181c", style = "normal", x2) => { doc.setFont("helvetica", style); doc.setFontSize(t); doc.setTextColor(...rgb(coul)); doc.text(latin(s), x, y, x2); };
    const date = new Date().toLocaleDateString("fr-FR", { day: "numeric", month: "long", year: "numeric" });

    ecrire(titre, M, 50, 20, "#16181c", "bold");
    const ph = Moteur.phase(pose);
    ecrire(`${nom.length > 60 ? nom.slice(0, 57) + "..." : nom} – ${libellePhase(ph)} – document du ${date}`, M, 67, 9, "#555a63");

    const c = cadre(pose, photo.width, photo.height), { cv } = decouper(photo, c, 2400);
    const e = Math.min((L - 2 * M) / cv.width, (H - 200) / cv.height), w = cv.width * e, h = cv.height * e, x0 = (L - w) / 2, y0 = 80, k = w / (c.x1 - c.x0);
    doc.addImage(cv.toDataURL("image/jpeg", 0.92), "JPEG", x0, y0, w, h);
    const mesurer = (s, t, gras) => { doc.setFont("helvetica", gras ? "bold" : "normal"); return doc.getStringUnitWidth(latin(s)) * t; };
    const { traces, liste } = Annotation.composer({ pose, photo, vue: { k, ox: -c.x0 * k, oy: -c.y0 * k }, w, h, o, police: 6.4 * o.taille, mesurer });
    doc.setLineCap("round"); doc.setLineJoin("round");
    for (const a of traces) tracer(doc, a, x0, y0);

    // légende
    let x = M, y = y0 + h + 20;
    const cle = (coul, s, forme) => {
      const l = doc.getStringUnitWidth(latin(s)) * 8.5 + 26; if (x + l > L - M) { x = M; y += 14; }
      if (forme === "X") { doc.setDrawColor(90, 95, 104); doc.setLineWidth(1.6); doc.line(x + 1, y - 6, x + 7, y); doc.line(x + 7, y - 6, x + 1, y); }
      else { doc.setFillColor(...rgb(coul)); doc.setDrawColor(60, 60, 60); doc.setLineWidth(0.4); if (forme) doc.lines([[4, 4], [-4, 4], [-4, -4], [4, -4]], x + 4, y - 7, [1, 1], "FD", true); else doc.rect(x, y - 6.5, 8, 7, "FD"); }
      ecrire(s, x + 13, y, 8.5); x += l;
    };
    doc.setFont("helvetica", "normal");
    const K = Annotation.COULEURS;
    if (o.equipage) cle(K.mH, "Mission avec équipage", "H");
    if (o.robots) cle(K.mR, "Atterrissage automatique", "R");
    if (o.impacts) cle(K.mX, "Impact ou perte", "X");
    if (o.mers) cle(K.M, "Mers, lacs, golfes"); if (o.monts) cle(K.H, "Monts et caps"); if (o.crateres) cle(K.C, "Cratères"); if (o.reliefs) cle(K.R, "Vallées, failles, rainures");
    y += 18;
    if (o.cardinaux) ecrire("Points cardinaux lunaires (convention UAI) : l'est est du côté de la Mer des Crises. Dans le ciel, est et ouest sont inversés.", M, y, 8, "#555a63");

    // listes
    const nouvelle = (t) => { doc.addPage(); ecrire(t, M, 50, 15, "#16181c", "bold"); return 74; };
    if (liste.missions.length) {
      y = nouvelle("Sites de missions sur cette photo");
      const col = [M, M + 92, M + 158, M + 218, M + 296, M + 330];
      const entete = () => { ["Mission", "Pays", "Date", "Position", "Soleil", "Remarque"].forEach((s, i) => ecrire(s, col[i], y, 8.5, "#555a63", "bold")); y += 6; doc.setDrawColor(150, 150, 150); doc.setLineWidth(0.5); doc.line(M, y, L - M, y); y += 13; };
      entete();
      for (const m of liste.missions) {
        if (y > H - 40) { y = nouvelle("Sites de missions (suite)"); entete(); }
        [m.nom, m.pays, m.date.split("-").reverse().join("/"), coord(m.lat, m.lon, o.fr), m.jour ? "jour" : "nuit", m.note].forEach((s, i) => ecrire(s, col[i], y, 8.5, "#16181c", i ? "normal" : "bold"));
        y += 15;
      }
    }
    const noms = { M: "Mers, lacs, golfes et marais", H: "Monts et caps", C: "Cratères", R: "Vallées, failles et rainures" };
    if (liste.formations.length) {
      y = nouvelle("Formations nommées sur cette photo"); let colonne = 0; const lc = (L - 2 * M) / 3;
      const suite = (n) => { if (y + n > H - 36) { colonne++; y = 74; if (colonne > 2) { colonne = 0; y = nouvelle("Formations nommées (suite)"); } } };
      for (const g of "MHCR") {
        const l = liste.formations.filter((f) => f[2] === g).sort((a, b) => Annotation.nomDe(a, o.fr).localeCompare(Annotation.nomDe(b, o.fr), "fr")); if (!l.length) continue;
        suite(34); y += 4; ecrire(noms[g], M + colonne * lc, y, 9.5, "#16181c", "bold"); y += 13;
        for (const f of l) { suite(11); ecrire(Annotation.nomDe(f, o.fr), M + colonne * lc, y, 8); ecrire(km(f[5]), M + colonne * lc + lc - 16, y, 8, "#555a63", "normal", { align: "right" }); y += 10.5; }
        y += 6;
      }
    }
    const n = doc.getNumberOfPages();
    for (let i = 1; i <= n; i++) { doc.setPage(i); ecrire("Nomenclature : UAI / USGS. Cartes de référence : NASA LRO.", M, H - 18, 7, "#777c85"); ecrire(`${i} / ${n}`, L - M, H - 18, 7, "#777c85", "normal", { align: "right" }); }
    return doc.output("blob");
  }

  function tracer(doc, a, x0, y0) {
    const op = (v) => doc.setGState(new doc.GState({ opacity: v, "stroke-opacity": v })), c = rgb(a.coul), x = x0 + a.x, y = y0 + a.y;
    op(a.alpha); doc.setDrawColor(...c); doc.setFillColor(...c);
    if (a.t === "ligne") { doc.setLineWidth(a.ep * 0.55); const p = a.pts; doc.lines(p.slice(1).map((q, i) => [q[0] - p[i][0], q[1] - p[i][1]]), x0 + p[0][0], y0 + p[0][1], [1, 1], "S"); }
    else if (a.t === "losange") { doc.setDrawColor(0, 0, 0); doc.setLineWidth(a.r * 0.2); doc.lines([[a.r, a.r], [-a.r, a.r], [-a.r, -a.r], [a.r, -a.r]], x, y - a.r, [1, 1], "FD", true); }
    else if (a.t === "croix") { const q = a.r * 0.75; for (const [k, e] of [[[0, 0, 0], 0.95], [c, 0.45]]) { doc.setDrawColor(...k); doc.setLineWidth(a.r * e); doc.line(x - q, y - q, x + q, y + q); doc.line(x + q, y - q, x - q, y + q); } }
    else if (a.t === "texte") {
      doc.setFont("helvetica", a.gras ? "bold" : a.ital ? "italic" : "normal"); doc.setFontSize(a.taille); doc.setTextColor(...c);
      const s = latin(a.txt), px = x - doc.getStringUnitWidth(s) * a.taille / 2, py = y + a.taille * 0.35;
      doc.setDrawColor(0, 0, 0); doc.setLineWidth(a.taille * 0.2); op(0.8 * a.alpha); doc.text(s, px, py, { renderingMode: "stroke" });
      op(a.alpha); doc.text(s, px, py, { renderingMode: "fill" });
    }
    op(1);
  }

  const nb = (v, d) => v.toLocaleString("fr-FR", { maximumFractionDigits: d, useGrouping: false });
  const coord = (lat, lon, fr = true) => `${nb(Math.abs(lat), 1)}° ${lat < 0 ? "S" : "N"}, ${nb(Math.abs(lon), 1)}° ${lon < 0 ? (fr ? "O" : "W") : "E"}`;
  const km = (v) => `${nb(v, v < 20 ? 1 : 0)} km`;
  function libellePhase(p) {
    const f = Math.round(p.fraction * 100), s = p.croissante ? "croissante" : "décroissante";
    const n = f >= 98 ? "pleine Lune" : f <= 2 ? "nouvelle Lune" : f >= 56 ? `Lune gibbeuse ${s}` : f >= 44 ? (p.croissante ? "premier quartier" : "dernier quartier") : p.croissante ? "premier croissant" : "dernier croissant";
    return `${n}, ${f} % éclairée`;
  }
  return { pdf, png, coord, km, libellePhase, cadre };
})();
