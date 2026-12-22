"use strict";
const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* stockage indisponible */ } },
};
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const num = (x, d = 0) => x.toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const NAMES = { sun: "Soleil", moon: "Lune" }, ON = { sun: "le Soleil", moon: "la Lune" };
const COLORS = { sun: "#ffb52e", moon: "#5b8def" };
const DAY = 86400000;

const DEFAULT_SATS = [
  { norad: 25544, name: "ISS", sizeM: 109, on: true },
  { norad: 48274, name: "Tiangong", sizeM: 55, on: true },
  { norad: 20580, name: "Hubble", sizeM: 13, on: false },
];
let settings = { lat: 48.8566, lon: 2.3522, alt: 35, days: 15, radius: 50, minAlt: 10, sun: true, moon: true, onlyHere: false, ...store.get("settings", {}) };
let sats = store.get("sats", DEFAULT_SATS);
let reminders = store.get("reminders", {});
let results = [], selected = null, searchObs = null, tles = {}, job = 0, worker = null;

// ── Dates ────────────────────────────────────────────────────────────────────
const fmtDay = new Intl.DateTimeFormat("fr-FR", { weekday: "short", day: "numeric", month: "short" });
const fmtFull = new Intl.DateTimeFormat("fr-FR", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
const fmtTime = new Intl.DateTimeFormat("fr-FR", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const timeTenth = (ms) => { const r = Math.round(ms / 100) * 100; return `${fmtTime.format(r)},${Math.floor((r % 1000) / 100)}`; };
const isoDate = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const COMPASS = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"];
const compass = (az) => COMPASS[Math.round(az / 45) % 8];
function duration(s) { return s < 10 ? `${num(s, 2)} s` : `${num(s, 1)} s`; }

// ── Carte ────────────────────────────────────────────────────────────────────
const map = L.map("map", { worldCopyJump: true }).setView([settings.lat, settings.lon], 8);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
}).addTo(map);
L.control.scale({ imperial: false }).addTo(map);
const home = L.marker([settings.lat, settings.lon], { draggable: true, title: "Lieu d'observation" }).addTo(map);
const zone = L.circle([settings.lat, settings.lon], { radius: 1, color: "#6cb4ff", weight: 1, fillOpacity: 0.04, interactive: false }).addTo(map);
const overlay = L.layerGroup().addTo(map), live = L.layerGroup().addTo(map);
map.on("click", (e) => setPlace(e.latlng.lat, e.latlng.lng));
home.on("dragend", () => { const p = home.getLatLng(); setPlace(p.lat, p.lng); });

let elevationRequest = 0;
async function setPlace(lat, lon, alt) {
  lon = ((lon + 540) % 360) - 180;
  $("lat").value = lat.toFixed(5); $("lon").value = lon.toFixed(5);
  if (alt != null) $("alt").value = Math.round(alt);
  readForm();
  const request = ++elevationRequest;
  if (alt != null) return;
  try {
    const j = await getJson(`https://api.open-meteo.com/v1/elevation?latitude=${lat.toFixed(4)}&longitude=${lon.toFixed(4)}`);
    if (request === elevationRequest && Number.isFinite(j.elevation?.[0])) { $("alt").value = Math.round(j.elevation[0]); readForm(); }
  } catch { /* hors ligne : l'altitude saisie est conservée */ }
}
async function getJson(url) {
  const r = await fetch(url, { signal: AbortSignal.timeout(30000) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || `erreur ${r.status}`);
  return j;
}

// ── Formulaire ───────────────────────────────────────────────────────────────
function writeForm() {
  for (const k of ["lat", "lon", "alt", "days", "radius", "minAlt"]) $(k).value = settings[k];
  for (const k of ["sun", "moon", "onlyHere"]) $(k).checked = settings[k];
  $("start").value = isoDate(new Date());
  $("start").min = isoDate(new Date(Date.now() - 7 * DAY));
}
function readForm() {
  for (const k of ["lat", "lon", "alt", "days", "radius", "minAlt"]) if ($(k).value !== "" && $(k).validity.valid) settings[k] = +$(k).value;
  for (const k of ["sun", "moon", "onlyHere"]) settings[k] = $(k).checked;
  $("radiusOut").textContent = `${settings.radius} km`;
  $("minAltOut").textContent = `${settings.minAlt}°`;
  home.setLatLng([settings.lat, settings.lon]);
  zone.setLatLng([settings.lat, settings.lon]).setRadius(settings.radius * 1000);
  store.set("settings", settings);
}
function drawSats() {
  $("sats").innerHTML = sats.map((s, i) => `<label><input type="checkbox" data-i="${i}" ${s.on ? "checked" : ""}> ${esc(s.name)} <small>${s.norad}</small></label>`).join("");
  store.set("sats", sats);
}
function status(text, bad = false) { $("status").textContent = text; $("status").className = bad ? "bad" : ""; }

$("form").addEventListener("input", readForm);
$("sats").addEventListener("change", (e) => { sats[e.target.dataset.i].on = e.target.checked; drawSats(); showLive(); });
$("onlyHere").addEventListener("change", () => { readForm(); drawList(); });
$("night").addEventListener("click", () => $("night").setAttribute("aria-pressed", document.body.classList.toggle("night")));
$("addSat").addEventListener("click", addSat);
$("norad").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addSat(); } });
async function addSat() {
  const norad = +$("norad").value;
  if (!norad || !$("norad").validity.valid) return status("Le numéro NORAD comporte 1 à 5 chiffres.", true);
  const known = sats.find((s) => s.norad === norad);
  try {
    if (known) known.on = true;
    else { const t = await loadTle(norad); sats.push({ norad, name: t.name, on: true }); }
    $("norad").value = ""; drawSats(); status("");
  } catch (e) { status(`Satellite ${norad} introuvable : ${e.message}`, true); }
}

$("placeBtn").addEventListener("click", findPlace);
$("place").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); findPlace(); } });
async function findPlace() {
  const q = $("place").value.trim();
  if (!q) return;
  try {
    const j = await getJson(`https://geocoding-api.open-meteo.com/v1/search?count=6&language=fr&name=${encodeURIComponent(q)}`);
    const found = j.results || [];
    $("places").hidden = !found.length;
    $("places").replaceChildren(...found.map((p) => {
      const li = document.createElement("li"), b = document.createElement("button");
      b.type = "button"; b.textContent = [p.name, p.admin2 || p.admin1, p.country].filter(Boolean).join(", ");
      b.onclick = () => { $("places").hidden = true; $("place").value = p.name; setPlace(p.latitude, p.longitude, p.elevation); map.setView([p.latitude, p.longitude], 9); };
      li.append(b); return li;
    }));
    status(found.length ? "" : `Aucun lieu trouvé pour « ${q} ».`);
  } catch { status("Recherche de lieu indisponible. Cliquez sur la carte ou saisissez les coordonnées.", true); }
}
$("gps").addEventListener("click", () => {
  if (!navigator.geolocation) return status("Ce navigateur ne fournit pas la position.", true);
  status("Recherche de votre position…");
  navigator.geolocation.getCurrentPosition(
    ({ coords: c }) => { status(`Position trouvée à ${num(c.accuracy)} m près.`); setPlace(c.latitude, c.longitude); map.setView([c.latitude, c.longitude], 10); },
    () => status("Position indisponible. Autorisez la localisation dans Windows et dans le navigateur, ou cliquez sur la carte.", true),
    { enableHighAccuracy: true, timeout: 15000 });
});

// ── Recherche ────────────────────────────────────────────────────────────────
async function loadTle(norad) {
  const t = await getJson(`/api/tle?norad=${norad}`);
  return (tles[norad] = t);
}
$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  readForm();
  const bodies = ["sun", "moon"].filter((b) => settings[b]), active = sats.filter((s) => s.on);
  if (!bodies.length) return status("Cochez le Soleil ou la Lune.", true);
  if (!active.length) return status("Cochez au moins un satellite.", true);
  const id = ++job;
  worker?.terminate();
  $("go").disabled = true; $("progress").hidden = false; $("progress").value = 0;
  status("Téléchargement des orbites…");
  const notes = [], failed = [];
  const loaded = (await Promise.all(active.map(async (s) => {
    try {
      const t = await loadTle(s.norad);
      if (t.stale) notes.push(`${s.name} : orbite en cache du ${new Date(t.fetched * 1000).toLocaleDateString("fr-FR")}, connexion impossible.`);
      return { ...s, line1: t.line1, line2: t.line2 };
    } catch (err) { failed.push(`${s.name} : orbite indisponible (${err.message})`); return null; }
  }))).filter(Boolean);
  if (id !== job) return;
  if (!loaded.length) return finish(failed.join("\n"), true);
  showLive();

  const obs = { lat: settings.lat, lon: settings.lon, h: settings.alt / 1000 };
  const start = new Date(`${$("start").value}T00:00:00`), end = new Date(start);
  end.setDate(end.getDate() + settings.days);
  const searches = loaded.map((tle) => ({ tle, obs, start: +start, end: +end, radiusKm: settings.radius, minAlt: settings.minAlt, bodies }));
  const far = Math.max(...loaded.map((t) => (+end - TransitEngine.tleEpoch(t)) / DAY));
  if (far > 10) notes.push("Au-delà d'une dizaine de jours, l'heure et la position restent indicatives.");
  status("Calcul en cours…");
  worker = new Worker("worker.js");
  worker.onerror = (err) => finish(`Le calcul a échoué : ${err.message}`, true);
  worker.onmessage = ({ data }) => {
    if (data.job !== job) return;
    if (data.progress != null) { $("progress").value = data.progress; return; }
    results = data.results; searchObs = obs; selected = null;
    const problems = [...failed, ...data.errors];
    drawList(); showDetail();
    finish([...problems, ...notes].join("\n"), problems.length > 0);
    const first = visible().find((r) => r.time > Date.now());
    if (first) select(first.id);
  };
  worker.postMessage({ job: id, searches });
});
function finish(text, bad) { $("go").disabled = false; $("progress").hidden = true; status(text, bad); }

// ── Liste ────────────────────────────────────────────────────────────────────
const visible = () => results.filter((r) => !settings.onlyHere || r.here?.inside);
function moonShape(r) {
  const k = r.moonFrac, rx = Math.abs(1 - 2 * k).toFixed(3), a = r.brightLimb * 180 / Math.PI - 90;
  return `<circle r="1" fill="#3a4352"/><path transform="rotate(${a.toFixed(1)})" fill="#dfe5ee" d="M0-1A1 1 0 0 1 0 1A${rx} 1 0 0 ${k > 0.5 ? 1 : 0} 0-1Z"/>`;
}
const disc = (r) => (r.body === "sun" ? '<circle r="1" fill="#ffb52e"/>' : moonShape(r));
function drawList() {
  const rows = visible();
  $("count").textContent = searchObs ? (rows.length > 1 ? `${rows.length} transits` : rows.length ? "1 transit" : "Aucun transit") : "Transits";
  $("list").innerHTML = rows.map((r) => `
    <li><button type="button" class="${r.time < Date.now() ? "past" : ""}" data-id="${esc(r.id)}" aria-current="${r.id === selected?.id}">
      <svg class="disc" viewBox="-1.05 -1.05 2.1 2.1" aria-hidden="true">${disc(r)}</svg>
      <span class="when">${fmtDay.format(r.time)} · ${fmtTime.format(r.time)}</span>
      <span class="right">${r.here?.inside ? '<span class="good">Sur place</span>' : `${num(r.distanceKm)} km ${compass(r.bearing)}`}</span>
      <span class="sub">${esc(r.satName)} devant ${ON[r.body]}</span>
      <span class="right sub">${duration(r.center.duration)}</span>
    </button></li>`).join("") || `<li class="empty">${searchObs
      ? (results.length ? "Aucun transit visible sans déplacement. Décochez le filtre pour voir les autres." : "Aucun transit sur cette période. Augmentez le déplacement maximal ou la durée.")
      : "Choisissez votre lieu puis lancez le calcul."}</li>`;
}
$("list").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) select(b.dataset.id); });
function select(id) {
  selected = results.find((r) => r.id === id) || null;
  for (const b of $("list").querySelectorAll("button")) b.setAttribute("aria-current", b.dataset.id === id);
  showDetail();
}

// ── Détail ───────────────────────────────────────────────────────────────────
function diagram(r, c) {
  // Vue à l'œil nu, zénith en haut ; unité = rayon apparent de l'astre.
  const [px, py] = c.pathPoint, [vx, vy] = c.pathVel, v = Math.hypot(vx, vy), ux = vx / v, uy = vy / v;
  const L0 = 1.6, line = (k) => `${(px + ux * k).toFixed(3)} ${(-(py + uy * k)).toFixed(3)}`;
  const size = r.sizeM ? Math.max(0.02, (r.sizeM / 1000 / c.rangeKm) / (c.radiusArcmin / 60 * Math.PI / 180) / 2) : 0.03;
  const step = [0.1, 0.2, 0.5, 1, 2, 5].find((s) => s * v > size * 4) || 5;
  let dots = "";
  for (let i = -30; i <= 30; i++) { const k = i * step * v; if (Math.abs(k) < L0) dots += `<circle cx="${(px + ux * k).toFixed(3)}" cy="${(-(py + uy * k)).toFixed(3)}" r="${size.toFixed(3)}"/>`; }
  return { step, svg: `<svg viewBox="-1.35 -1.35 2.7 2.7" role="img" aria-label="Trajectoire apparente du satellite devant l'astre">
    ${disc(r)}
    <defs><marker id="arrow" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#ff5a47"/></marker></defs>
    <path d="M${line(-1.25)}L${line(1.25)}" stroke="#ff5a47" stroke-width=".018" marker-end="url(#arrow)"/>
    <g fill="#10151d" stroke="#ff5a47" stroke-width=".012">${dots}</g></svg>` };
}
function quality(age) {
  const a = Math.abs(age);
  if (a < 3) return ["good", "bonne"];
  if (a < 8) return ["warn", "moyenne, à recalculer la veille"];
  return ["bad", "indicative, à recalculer la veille"];
}
function showDetail() {
  overlay.clearLayers();
  const r = selected, el = $("detail");
  el.hidden = !r;
  if (!r) { map.invalidateSize(); return; }
  const here = r.here?.inside, c = here ? r.here : r.center, d = diagram(r, c), [qc, qt] = quality(r.ageDays);
  const size = r.sizeM ? r.sizeM / 1000 / c.rangeKm * 206265 : null;
  const row = (t, v) => `<div><dt>${t}</dt><dd>${v}</dd></div>`;
  const look = r.body === "sun" || c.sunlit ? (r.body === "sun" ? "silhouette sombre" : "éclairé par le Soleil") : "silhouette, dans l'ombre";
  const g = `${r.best.lat.toFixed(5)},${r.best.lon.toFixed(5)}`;
  el.innerHTML = `
    <figure>${d.svg}<figcaption>Zénith en haut. Un point toutes les ${num(d.step, 1)} s.</figcaption></figure>
    <div>
      <h2>${esc(r.satName)} devant ${ON[r.body]}</h2>
      <p class="lead">${fmtFull.format(c.time)} à <strong>${timeTenth(c.time)}</strong> <span id="countdown" class="small"></span></p>
      ${r.body === "sun" ? '<p class="danger">N\'observez jamais le Soleil sans filtre solaire adapté placé devant l\'objectif : risque de cécité.</p>' : ""}
      <dl>
        ${row("Depuis votre lieu", here ? `<span class="good">visible, ${duration(r.here.duration)}</span>` : `non visible${r.here ? `, passe à ${num(r.here.sepArcmin / 60, 1)}° du centre` : ""}`)}
        ${row("Meilleur point", `${num(r.distanceKm, 1)} km vers ${compass(r.bearing)}`)}
        ${row("Durée sur la ligne centrale", duration(r.center.duration))}
        ${row("Largeur de la bande", r.widthKm ? `${num(r.widthKm, 1)} km` : "–")}
        ${row(`Position (${NAMES[r.body]})`, `hauteur ${num(c.bodyAlt)}°, azimut ${num(c.bodyAz)}° ${compass(c.bodyAz)}`)}
        ${row("Distance du satellite", `${num(c.rangeKm)} km`)}
        ${row("Taille apparente", `${size ? `${num(size)}″ sur ` : "disque de "}${num(c.radiusArcmin * 2, 1)}′`)}
        ${row("Aspect du satellite", look)}
        ${r.body === "moon" ? row("Lune éclairée", `${num(r.moonFrac * 100)} %${r.moonFrac < 0.05 ? " (très difficile)" : ""}`) : ""}
        ${row("Précision", `<span class="${qc}">${qt}</span>`)}
        ${row("Nuages prévus", '<span id="clouds">…</span>')}
      </dl>
      <div class="actions">
        <a class="button" target="_blank" rel="noopener noreferrer" href="https://www.google.com/maps/dir/?api=1&destination=${g}">Itinéraire vers le meilleur point</a>
        <button type="button" id="ics">Ajouter à l'agenda</button>
        <button type="button" id="remind"></button>
        <button type="button" id="move">Observer depuis le meilleur point</button>
      </div>
    </div>`;
  $("ics").onclick = () => downloadIcs(r, c, here);
  $("remind").onclick = () => toggleReminder(r, c);
  $("move").onclick = () => { setPlace(r.best.lat, r.best.lon); $("form").requestSubmit(); };
  drawReminder(r); tick(); clouds(r, here);
  map.invalidateSize({ animate: false }); // le panneau rempli a réduit la carte

  // Longitudes dépliées autour de l'observateur, pour les zones proches du 180e méridien.
  const wrap = (p) => [p[0], searchObs.lon + ((p[1] - searchObs.lon + 540) % 360) - 180];
  const color = COLORS[r.body], p = r.path;
  L.polygon([...p.left.map(wrap), ...p.right.map(wrap).reverse()], { color, weight: 1, fillOpacity: 0.28, interactive: false }).addTo(overlay);
  L.polyline(p.center.map(wrap), { color: "#e0301e", weight: 2, interactive: false }).addTo(overlay);
  const best = wrap([r.best.lat, r.best.lon]);
  L.circleMarker(best, { radius: 7, color: "#fff", weight: 2, fillColor: "#e0301e", fillOpacity: 1 })
    .bindTooltip(`Meilleur point<br>${timeTenth(r.time)}`, { permanent: true, direction: "top", offset: [0, -8] }).addTo(overlay);
  const span = L.latLng(searchObs.lat, searchObs.lon).toBounds(Math.max(30000, r.distanceKm * 2200));
  map.fitBounds(span.extend(best), { animate: false });
}
async function clouds(r, here) {
  const p = here ? searchObs : r.best, days = (r.time - Date.now()) / DAY;
  let text = "disponible 15 jours avant";
  if (days < 0) text = "transit passé";
  else if (days < 15) {
    try {
      const j = await getJson(`https://api.open-meteo.com/v1/forecast?latitude=${p.lat.toFixed(3)}&longitude=${p.lon.toFixed(3)}&hourly=cloud_cover&timeformat=unixtime&forecast_days=16`);
      const i = j.hourly.time.indexOf(Math.round(r.time / 3600000) * 3600), v = j.hourly.cloud_cover[i];
      text = v == null ? "indisponible" : `${v} %`;
    } catch { text = "indisponible"; }
  }
  if (selected === r && $("clouds")) $("clouds").textContent = text;
}
function downloadIcs(r, c, here) {
  const z = (ms) => new Date(ms).toISOString().replace(/[-:]|\.\d+/g, "");
  const clean = (s) => s.replace(/[\\;,]/g, "\\$&").replace(/\n/g, "\\n");
  const p = here ? searchObs : r.best, place = `${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}`;
  const text = `Instant du transit : ${timeTenth(c.time)}\nDurée : ${duration(c.duration)}\nHauteur ${num(c.bodyAlt)}°, azimut ${num(c.bodyAz)}°\nLieu : ${place}\nRecalculez la veille : l'orbite évolue.`;
  const lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Transit ISS//FR", "BEGIN:VEVENT", `UID:${r.id}@transit-iss.local`, `DTSTAMP:${z(Date.now())}`,
    `DTSTART:${z(c.time - 60000)}`, `DTEND:${z(c.time + 60000)}`, `SUMMARY:${clean(`${r.satName} devant ${ON[r.body]}`)}`, `LOCATION:${clean(place)}`, `DESCRIPTION:${clean(text)}`,
    "BEGIN:VALARM", "ACTION:DISPLAY", "DESCRIPTION:Transit", "TRIGGER:-PT2H", "END:VALARM", "END:VEVENT", "END:VCALENDAR"];
  // Lignes limitées à 75 octets par la norme iCalendar.
  const fold = (l) => { let out = "", n = 0; for (const ch of l) { const b = new TextEncoder().encode(ch).length; if (n + b > 73) { out += "\r\n "; n = 1; } out += ch; n += b; } return out; };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.map(fold).join("\r\n") + "\r\n"], { type: "text/calendar" }));
  a.download = `transit-${isoDate(new Date(c.time))}-${r.satName.replace(/[^\w-]+/g, "_")}.ics`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ── Rappels (tant que l'application est ouverte) ─────────────────────────────
function drawReminder(r) { if ($("remind")) $("remind").textContent = reminders[r.id] ? "Annuler le rappel" : "Me rappeler 15 min avant"; }
async function toggleReminder(r, c) {
  if (reminders[r.id]) delete reminders[r.id];
  else {
    if (!("Notification" in window) || (await Notification.requestPermission()) !== "granted")
      return status("Les notifications sont bloquées par le navigateur. Utilisez « Ajouter à l'agenda ».", true);
    reminders[r.id] = { time: c.time, text: `${r.satName} devant ${ON[r.body]} à ${fmtTime.format(c.time)}` };
    status("Rappel enregistré. Gardez cette page ouverte pour le recevoir.");
  }
  store.set("reminders", reminders); drawReminder(r);
}
function checkReminders() {
  const now = Date.now();
  for (const [id, m] of Object.entries(reminders)) {
    if (m.time - now > 15 * 60000) continue;
    if (m.time > now && Notification.permission === "granted") new Notification("Transit imminent", { body: m.text });
    delete reminders[id]; store.set("reminders", reminders);
    if (selected) drawReminder(selected);
  }
}
function tick() {
  const el = $("countdown");
  if (!el || !selected) return;
  const s = Math.round((selected.time - Date.now()) / 1000);
  if (s < 0) { el.textContent = "(passé)"; return; }
  const d = Math.floor(s / 86400), h = Math.floor(s / 3600) % 24, m = Math.floor(s / 60) % 60;
  el.textContent = d ? `dans ${d} j ${h} h` : h ? `dans ${h} h ${m} min` : `dans ${m} min ${s % 60} s`;
}

// ── Satellites en direct ─────────────────────────────────────────────────────
let liveMarkers = [];
function showLive() {
  live.clearLayers(); liveMarkers = [];
  for (const s of sats.filter((x) => x.on && tles[x.norad])) {
    const icon = L.divIcon({ className: "", html: '<div class="sat-icon"></div>', iconSize: [14, 14] });
    liveMarkers.push([tles[s.norad], L.marker([0, 0], { icon, interactive: true }).bindTooltip(esc(s.name), { permanent: true, direction: "right", offset: [8, 0] }).addTo(live)]);
  }
  moveLive();
}
function moveLive() {
  for (const [t, m] of liveMarkers) { const p = TransitEngine.position(t, Date.now()); if (p) m.setLatLng([p.lat, p.lon]); }
}

writeForm(); readForm(); drawSats(); drawList();
$("tz").textContent = `Heures locales de ce PC (${Intl.DateTimeFormat().resolvedOptions().timeZone}).`;
setInterval(() => { tick(); moveLive(); }, 1000);
setInterval(checkReminders, 10000); checkReminders();
