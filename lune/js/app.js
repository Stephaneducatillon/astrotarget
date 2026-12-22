// Interface : dépôt de photo, analyse, affichage, réglages, export.
{
  const $ = (id) => document.getElementById(id), D = Moteur.DEG;
  const toile = $("toile"), ctx = toile.getContext("2d"), scene = $("scene");
  const CASES = ["cardinaux", "equipage", "robots", "impacts", "mers", "monts", "crateres", "reliefs", "nuit", "grille"];
  let photo = null, nom = "", pose = null, poses = [], auto = null, choix = 0, vue = null, cible = null, cartes = null, tour = 0, occupe = false;

  // --- préférences conservées d'une visite à l'autre
  const lire = () => { try { return JSON.parse(localStorage.getItem("carte-lune")) || {}; } catch { return {}; } };
  const pref = lire();
  for (const c of CASES) if (c in pref) $(c).checked = pref[c];
  for (const c of ["densite", "taille", "langue"]) if (c in pref) $(c).value = pref[c];
  const options = () => ({ ...Object.fromEntries(CASES.map((c) => [c, $(c).checked])), densite: +$("densite").value, taille: +$("taille").value, fr: $("langue").value === "fr" });
  const garder = () => { try { localStorage.setItem("carte-lune", JSON.stringify({ ...Object.fromEntries(CASES.map((c) => [c, $(c).checked])), densite: $("densite").value, taille: $("taille").value, langue: $("langue").value })); } catch { /* stockage indisponible */ } };
  const dire = (s, alerte = false) => { $("etat").textContent = s; $("etat").classList.toggle("alerte", alerte); };

  // --- images
  const charger = (url) => new Promise((ok, ko) => { const i = new Image(); i.onload = () => ok(i); i.onerror = ko; i.src = url; });
  function gris(source, w, h) {
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const x = c.getContext("2d", { willReadFrequently: true }); x.imageSmoothingQuality = "high"; x.drawImage(source, 0, 0, w, h);
    const p = x.getImageData(0, 0, w, h).data, d = new Float32Array(w * h);
    for (let i = 0; i < d.length; i++) d[i] = (p[4 * i] + p[4 * i + 1] + p[4 * i + 2]) / 765;
    return { w, h, d };
  }
  async function preparer() {
    if (cartes) return cartes;
    const [a, r] = await Promise.all([charger(CARTE_ALBEDO), charger(CARTE_RELIEF)]);
    return (cartes = Moteur.preparerCartes(gris(a, a.width, a.height), gris(r, r.width, r.height)));
  }

  async function ouvrir(fichier) {
    const url = URL.createObjectURL(fichier);
    try {
      const i = await charger(url);
      await installer(i, i.naturalWidth, i.naturalHeight, fichier.name || "Photo collée");
    } catch (e) {
      console.error(e);
      dire("Ce fichier n'est pas lisible comme image. Utilisez un JPEG, un PNG ou un WebP ; convertissez d'abord les formats TIFF, FITS, RAW et HEIC.", true);
    } finally { URL.revokeObjectURL(url); }
  }
  async function installer(source, w, h, titre) {
    const k = Math.min(1, 6000 / Math.max(w, h)), c = document.createElement("canvas");
    c.width = Math.round(w * k); c.height = Math.round(h * k); c.getContext("2d").drawImage(source, 0, 0, c.width, c.height);
    photo = c; nom = titre; pose = null; cible = null; $("cherche").value = ""; $("depot").hidden = true; $("zoom").hidden = false; $("info").hidden = true;
    $("calage").open = false; cadrer(); await analyser(null);
  }

  async function analyser(disque) {
    const moi = ++tour, k = Math.min(1, 1400 / Math.max(photo.width, photo.height));
    occuper(true); $("barre").value = 0; $("etape").textContent = "Recherche du disque"; dire("Analyse en cours…");
    let l = [];
    try {
      const c = await preparer(), im = gris(photo, Math.round(photo.width * k), Math.round(photo.height * k));
      l = await Moteur.analyser(im, c, {
        disque: disque && { cx: disque.cx * k, cy: disque.cy * k, r: disque.r * k },
        avance: (v) => { if (moi === tour) { $("barre").value = v; $("etape").textContent = v < 0.45 ? "Recherche de l'orientation" : v < 0.9 ? "Comparaison avec la carte de la Lune" : "Réglage fin"; } },
        pause: () => new Promise((ok) => setTimeout(ok)),
      });
    } catch (e) { console.error(e); }
    if (moi !== tour) return; // une autre photo a été ouverte entre-temps
    occuper(false); $("reglages").hidden = false;
    poses = l.filter((p) => p.note > 0).map((p) => ({ ...p, cx: p.cx / k, cy: p.cy / k, r: p.r / k })); choix = 0;
    if (!poses.length) {
      pose = disque ? { ...disque } : { cx: photo.width / 2, cy: photo.height / 2, r: Math.min(photo.width, photo.height) * 0.42, rot: 0, lon0: 0, lat0: 0, sol: 0, miroir: 1 };
      auto = { ...pose }; $("calage").open = true;
      dire("Je n'ai pas trouvé le bord de la Lune. Placez le disque sur la photo, puis relancez l'analyse.", true);
    } else {
      pose = { ...poses[0] }; auto = { ...pose };
      const marge = poses.length > 1 ? pose.note - poses[1].note : 1, ph = Export.libellePhase(Moteur.phase(pose));
      const sens = pose.miroir < 0 ? " Image en miroir." : "";
      if (pose.note > 0.7 && marge > 0.05) dire(`Lune reconnue : ${ph}.${sens}`);
      else if (pose.note > 0.5) dire(`Lune reconnue, à vérifier : ${ph}.${sens} Si les noms sont décalés, ouvrez « Corriger le calage ».`);
      else { dire(`Résultat incertain : ${ph}. Comparez avec les mers visibles, ou essayez « Autre orientation ».`, true); $("calage").open = true; }
    }
    cadrer(); curseurs(); peindre();
  }
  function occuper(v) { occupe = v; $("attente").hidden = !v; for (const b of ["pdf", "png", "relancer", "autre", "annuler"]) $(b).disabled = v; peindre(); }

  // --- affichage
  let demande = 0;
  const peindre = () => { if (!demande) demande = requestAnimationFrame(() => { demande = 0; dessin(); }); };
  function dessin() {
    const q = devicePixelRatio || 1, w = toile.clientWidth, h = toile.clientHeight;
    if (toile.width !== Math.round(w * q) || toile.height !== Math.round(h * q)) { toile.width = Math.round(w * q); toile.height = Math.round(h * q); }
    ctx.setTransform(q, 0, 0, q, 0, 0); ctx.clearRect(0, 0, w, h);
    if (!photo || !vue) return;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(photo, vue.ox, vue.oy, photo.width * vue.k, photo.height * vue.k);
    if (!pose || occupe) return;
    const o = options(), { traces } = Annotation.composer({ pose, photo, vue, w, h, o, police: 13 * o.taille, mesurer: Annotation.mesureur(ctx), cible });
    if ($("calage").open) traces.push({ t: "cercle", x: pose.cx * vue.k + vue.ox, y: pose.cy * vue.k + vue.oy, r: pose.r * vue.k, coul: "#ffe14d", ep: 1.5, alpha: 0.9 });
    Annotation.dessiner(ctx, traces);
  }
  function cadrer() {
    const w = toile.clientWidth, h = toile.clientHeight;
    const c = pose ? Export.cadre(pose, photo.width, photo.height) : { x0: 0, y0: 0, x1: photo.width, y1: photo.height };
    const k = Math.min(w / (c.x1 - c.x0), h / (c.y1 - c.y0)) * 0.98;
    vue = { k, ox: w / 2 - (c.x0 + c.x1) / 2 * k, oy: h / 2 - (c.y0 + c.y1) / 2 * k }; peindre();
  }
  function zoomer(f, x = toile.clientWidth / 2, y = toile.clientHeight / 2) {
    if (!vue) return;
    const k = Math.max(0.02, Math.min(12, vue.k * f)); f = k / vue.k;
    vue = { k, ox: x - (x - vue.ox) * f, oy: y - (y - vue.oy) * f }; peindre();
  }

  // --- souris et doigts
  const doigts = new Map(); let geste = null, bouge = 0;
  const lieu = (e) => { const b = toile.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top]; };
  toile.addEventListener("pointerdown", (e) => {
    if (!photo) return;
    toile.setPointerCapture(e.pointerId); const [x, y] = lieu(e); doigts.set(e.pointerId, [x, y]); bouge = 0; geste = "vue";
    if ($("calage").open && pose && !occupe && doigts.size === 1) {
      const d = Math.hypot(x - pose.cx * vue.k - vue.ox, y - pose.cy * vue.k - vue.oy) - pose.r * vue.k;
      geste = Math.abs(d) < 14 ? "taille" : d < 0 ? "disque" : "vue";
    }
  });
  toile.addEventListener("pointermove", (e) => {
    const [x, y] = lieu(e), a = doigts.get(e.pointerId);
    if (!a) return;
    const dx = x - a[0], dy = y - a[1]; bouge += Math.abs(dx) + Math.abs(dy);
    if (doigts.size === 2) {
      const b = [...doigts.entries()].find(([i]) => i !== e.pointerId)[1];
      vue.ox += dx / 2; vue.oy += dy / 2; zoomer(Math.hypot(x - b[0], y - b[1]) / Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1])), (x + b[0]) / 2, (y + b[1]) / 2);
    } else if (geste === "disque") { pose.cx += dx / vue.k; pose.cy += dy / vue.k; }
    else if (geste === "taille") pose.r = Math.max(5, Math.hypot(x - pose.cx * vue.k - vue.ox, y - pose.cy * vue.k - vue.oy) / vue.k);
    else { vue.ox += dx; vue.oy += dy; }
    doigts.set(e.pointerId, [x, y]); peindre();
  });
  const lever = (e) => { if (doigts.delete(e.pointerId) && e.type === "pointerup" && bouge < 6 && pose && !occupe) identifier(...lieu(e)); };
  toile.addEventListener("pointerup", lever); toile.addEventListener("pointercancel", lever);
  toile.addEventListener("wheel", (e) => { e.preventDefault(); zoomer(Math.exp(-e.deltaY * 0.0015), ...lieu(e)); }, { passive: false });
  $("plus").onclick = () => zoomer(1.4); $("moins").onclick = () => zoomer(1 / 1.4); $("cadrer").onclick = cadrer;

  // clic : dit ce qui se trouve à cet endroit
  const TYPES = { M: "mer, lac ou golfe", H: "mont ou cap", C: "cratère", R: "vallée, faille ou rainure" };
  function annoncer(s) { $("info").textContent = s; $("info").hidden = !s; }
  function identifier(x, y) {
    const px = (x - vue.ox) / vue.k, py = (y - vue.oy) / vue.k, R = Moteur.repere(pose), l = R.localiser(px, py), o = options();
    cible = null; if (!l) { annoncer(""); return peindre(); }
    for (const m of MISSIONS) { const p = R.projeter(m.lat, m.lon); if (p.z > 0 && Math.hypot(p.x - px, p.y - py) * vue.k < 12) return montrer(m); }
    let mieux = null;
    for (const f of FORMATIONS) {
      const p = R.projeter(f[3], f[4]); if (p.z < 0) continue;
      // distance rapportée à la taille : on préfère le plus petit objet contenant le point
      const c = Math.sin(l.lat * D) * Math.sin(f[3] * D) + Math.cos(l.lat * D) * Math.cos(f[3] * D) * Math.cos((l.lon - f[4]) * D);
      const km = Math.acos(Math.min(1, c)) * 1737.4, rayon = f[5] / 2 * (f[2] === "C" ? 1 : f[2] === "M" ? 0.8 : 0.3);
      if (km < rayon + 6 / vue.k / pose.r * 1737.4 && (!mieux || f[5] < mieux[5])) mieux = f;
    }
    if (mieux) return montrer(mieux);
    annoncer(Export.coord(l.lat, l.lon, o.fr)); peindre();
  }
  function montrer(a) {
    const o = options();
    if (Array.isArray(a)) {
      cible = { lat: a[3], lon: a[4], km: a[2] === "C" ? a[5] : 0 };
      const n = Annotation.nomDe(a, o.fr);
      annoncer(`${n}${n !== a[0] ? ` (${a[0]})` : ""}, ${TYPES[a[2]]}, ${Export.km(a[5])}, ${Export.coord(a[3], a[4], o.fr)}`);
    } else { cible = { lat: a.lat, lon: a.lon }; annoncer(`${a.nom}, ${a.pays}, ${a.date.split("-").reverse().join("/")}. ${a.note}. ${Export.coord(a.lat, a.lon, o.fr)}`); }
    peindre();
  }

  // recherche
  const plat = (s) => s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase().trim();
  $("noms").append(...MISSIONS.map((m) => m.nom).concat(FORMATIONS.flatMap((f) => (f[1] && f[1] !== f[0] ? [f[1], f[0]] : [f[0]]))).map((n) => { const e = document.createElement("option"); e.value = n; return e; }));
  function chercher() {
    const s = plat($("cherche").value); if (!s || !pose) return;
    const tout = MISSIONS.concat(FORMATIONS), n = (a) => (Array.isArray(a) ? [a[0], a[1], a[6]].filter(Boolean) : [a.nom]).map(plat);
    const a = tout.find((a) => n(a).includes(s)) || tout.find((a) => n(a).some((q) => q.startsWith(s))) || tout.find((a) => n(a).some((q) => q.includes(s)));
    if (!a) return annoncer(`Aucun nom ne correspond à « ${$("cherche").value} ».`);
    const p = Moteur.repere(pose).projeter(...(Array.isArray(a) ? [a[3], a[4]] : [a.lat, a.lon])); montrer(a);
    if (p.z <= 0) return annoncer(`${$("info").textContent}. Hors de la face visible sur cette photo.`);
    vue.k = Math.max(vue.k, 1.8 * Math.min(toile.clientWidth, toile.clientHeight) / 2 / pose.r);
    vue.ox = toile.clientWidth / 2 - p.x * vue.k; vue.oy = toile.clientHeight / 2 - p.y * vue.k; peindre();
  }
  $("cherche").addEventListener("change", chercher);

  // --- réglages
  for (const c of [...CASES, "densite", "taille", "langue"]) $(c).addEventListener("input", () => { garder(); peindre(); });
  function curseurs() {
    if (!pose) return;
    for (const c of ["rot", "lon0", "lat0"]) { $(c).value = pose[c] / D; $("v" + c).textContent = (pose[c] / D).toFixed(1).replace(".", ",") + "°"; }
    $("miroir").checked = pose.miroir < 0; $("autre").hidden = poses.length < 2;
  }
  for (const c of ["rot", "lon0", "lat0"]) $(c).addEventListener("input", () => {
    // le Soleil suit la rotation de libration : la phase visible ne change pas
    if (c === "lon0") pose.sol += $(c).value * D - pose.lon0;
    pose[c] = $(c).value * D; curseurs(); peindre();
  });
  $("miroir").addEventListener("change", () => { pose.miroir = $("miroir").checked ? -1 : 1; pose.sol = 2 * pose.lon0 - pose.sol; peindre(); });
  $("calage").addEventListener("toggle", () => { toile.classList.toggle("calage", $("calage").open); peindre(); });
  $("relancer").onclick = () => analyser({ ...pose });
  $("annuler").onclick = () => { pose = { ...auto }; curseurs(); peindre(); };
  $("autre").onclick = () => { choix = (choix + 1) % poses.length; pose = { ...poses[choix] }; auto = { ...pose }; curseurs(); peindre(); dire(`Orientation ${choix + 1} sur ${poses.length} : ${Export.libellePhase(Moteur.phase(pose))}.`); };

  // --- enregistrement
  async function enregistrer(ext, fabriquer) {
    if (!pose) return;
    const fichier = `${nom.replace(/\.[^.]+$/, "").replace(/[\\/:*?"<>|]+/g, "-") || "lune"}-annotee.${ext}`;
    try {
      const data = await fabriquer({ photo, pose, o: options(), nom, titre: "Carte annotée de la Lune" });
      if (window.claude?.use) { // page hébergée sur claude.ai
        const d = await window.claude.use("downloads");
        if (!d) return dire("L'enregistrement n'est pas disponible dans cet affichage. Utilisez la version Windows.", true);
        await d.save({ filename: fichier, data });
      } else {
        const a = document.createElement("a"); a.href = URL.createObjectURL(data); a.download = fichier; document.body.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 60000);
      }
      dire(`${fichier} est enregistré.`);
    } catch (e) {
      if (e?.code === "declined") return dire("Enregistrement annulé.");
      console.error(e); dire("L'enregistrement a échoué. Réessayez, ou ouvrez une photo plus petite.", true);
    }
  }
  $("pdf").onclick = () => enregistrer("pdf", Export.pdf);
  $("png").onclick = () => enregistrer("png", Export.png);

  // --- arrivée des photos
  $("ouvrir").onclick = () => $("fichier").click();
  $("fichier").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) ouvrir(f); });
  for (const t of ["dragenter", "dragover"]) addEventListener(t, (e) => { e.preventDefault(); scene.classList.add("survol"); });
  addEventListener("dragleave", (e) => { if (!e.relatedTarget) scene.classList.remove("survol"); });
  addEventListener("drop", (e) => { e.preventDefault(); scene.classList.remove("survol"); const f = e.dataTransfer.files[0]; if (f) ouvrir(f); });
  addEventListener("paste", (e) => { const f = [...e.clipboardData.files].find((f) => f.type.startsWith("image/")); if (f) ouvrir(f); });

  // exemple : Lune gibbeuse de synthèse, calculée à partir des cartes NASA
  $("exemple").onclick = async () => {
    const c = await preparer(), N = 900, cv = document.createElement("canvas"); cv.width = cv.height = N;
    const x = cv.getContext("2d"), im = x.createImageData(N, N), v = Moteur.simuler(c, N, { cx: 450, cy: 450, r: 370, rot: -0.35, lon0: 0.06, lat0: -0.05, sol: 0.95, miroir: 1 });
    for (let i = 0; i < v.length; i++) { const g = Math.min(255, v[i] * 255); im.data.set([g, g * 0.98, g * 0.94, 255], 4 * i); }
    x.putImageData(im, 0, 0); installer(cv, N, N, "Exemple (image de synthèse)");
  };
  new ResizeObserver(() => { if (photo) cadrer(); else peindre(); }).observe(toile);
}
