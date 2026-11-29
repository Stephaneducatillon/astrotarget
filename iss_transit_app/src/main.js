import { Capacitor } from '@capacitor/core';
import { Geolocation } from '@capacitor/geolocation';
import L from 'leaflet';
import { Ephemeris, findTransits, instrumentInfo, destinationPoint } from './engine.js';
import { INSTRUMENTS, findInstrument } from './instruments.js';
import { fetchTle, loadCachedTle, parseManualTle, saveTle } from './tle.js';

const $ = (id) => document.getElementById(id);
const SETTINGS_KEY = 'isstransit.settings';
const DAYS = 15;
let lastResults = [];
let lastObserver = null;
let map = null;
let countdownTimer = null;

// ------------------------------------------------------------ utilitaires
const fmt = (x, d = 1) => (x == null || !isFinite(x) ? '–' : x.toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d }));
const COMPASS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSO', 'SO', 'OSO', 'O', 'ONO', 'NO', 'NNO'];
const compass = (deg) => COMPASS[Math.round(((deg % 360) + 360) % 360 / 22.5) % 16];
const bodyName = (b) => (b === 'sun' ? 'Soleil' : 'Lune');
const bodyIcon = (b) => (b === 'sun' ? '☀️' : '🌙');
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function fmtDate(ms) {
  return new Date(ms).toLocaleDateString('fr-FR', { weekday: 'long', day: 'numeric', month: 'long' });
}
function fmtTime(ms, tenths = true) {
  const d = new Date(ms);
  const base = d.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  return tenths ? `${base},${Math.floor((d.getMilliseconds()) / 100)}` : base;
}
function fmtDuration(s) {
  if (s < 0) return 'passé';
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60), sec = Math.floor(s % 60);
  if (d > 0) return `dans ${d} j ${h} h ${m} min`;
  if (h > 0) return `dans ${h} h ${m} min ${sec} s`;
  return `dans ${m} min ${sec} s`;
}
function fmtExposure(s) {
  if (!isFinite(s) || s <= 0) return '–';
  if (s >= 1) return fmt(s, 1) + ' s';
  return '1/' + Math.round(1 / s).toLocaleString('fr-FR') + ' s';
}

function loadSettings() {
  try { return JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {}; } catch { return {}; }
}
function saveSettings() {
  const s = {
    lat: $('lat').value, lon: $('lon').value, alt: $('alt').value, dist: $('dist').value,
    instrument: $('instrument').value, barlow: $('barlow').value,
    cFocal: $('cFocal').value, cPixel: $('cPixel').value, cW: $('cW').value, cH: $('cH').value,
    sun: $('tSun').checked, moon: $('tMoon').checked, minAlt: $('minAlt').value,
  };
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(s)); } catch { /* ignore */ }
}

// ------------------------------------------------------------ instrument
function currentInstrument() {
  const base = findInstrument($('instrument').value);
  const barlow = parseFloat($('barlow').value) || 1;
  const inst = { ...base };
  if (base.custom) {
    inst.focalMm = parseFloat($('cFocal').value) || base.focalMm;
    inst.pixelUm = parseFloat($('cPixel').value) || base.pixelUm;
    inst.sensorWmm = parseFloat($('cW').value) || base.sensorWmm;
    inst.sensorHmm = parseFloat($('cH').value) || base.sensorHmm;
    inst.name = `Instrument personnalisé (${inst.focalMm} mm)`;
  }
  inst.focalMm *= barlow;
  if (barlow !== 1) inst.name += ` ×${barlow}`;
  return inst;
}

function updateFovInfo() {
  const base = findInstrument($('instrument').value);
  $('customBox').classList.toggle('hidden', !base.custom);
  const inst = currentInstrument();
  const i = instrumentInfo(inst);
  const moonFits = Math.min(i.fovW, i.fovH) >= 0.55;
  $('fovInfo').innerHTML = `Champ : <b>${fmt(i.fovW, 2)}° × ${fmt(i.fovH, 2)}°</b> · échantillonnage ${fmt(i.pixScaleArcsec, 2)}″/pixel<br>` +
    (moonFits ? '✅ Le disque entier de la Lune / du Soleil tient dans le champ.' : '⚠️ Champ plus petit que la Lune / le Soleil : seule une partie du disque sera visible, l\'ISS peut passer hors champ.');
}

function fillInstruments(selected) {
  const sel = $('instrument');
  sel.innerHTML = INSTRUMENTS.map((g) => `<optgroup label="${escapeHtml(g.group)}">${g.items.map((i) => `<option value="${i.id}">${escapeHtml(i.name)}</option>`).join('')}</optgroup>`).join('');
  sel.value = selected || 'seestar-s50';
  if (!sel.value) sel.value = 'seestar-s50';
}

// ------------------------------------------------------------ GPS
async function locate() {
  const btn = $('btnGps');
  btn.disabled = true;
  $('gpsStatus').textContent = 'Recherche de la position GPS…';
  try {
    let pos;
    if (Capacitor.isNativePlatform()) {
      const perm = await Geolocation.checkPermissions();
      if (perm.location !== 'granted') {
        const req = await Geolocation.requestPermissions({ permissions: ['location'] });
        if (req.location !== 'granted' && req.coarseLocation !== 'granted') throw new Error('Autorisation de localisation refusée');
      }
      pos = await Geolocation.getCurrentPosition({ enableHighAccuracy: true, timeout: 30000, maximumAge: 60000 });
    } else {
      pos = await new Promise((res, rej) => {
        if (!navigator.geolocation) return rej(new Error('Géolocalisation non disponible'));
        navigator.geolocation.getCurrentPosition(res, rej, { enableHighAccuracy: true, timeout: 30000, maximumAge: 60000 });
      });
    }
    const c = pos.coords;
    $('lat').value = c.latitude.toFixed(5);
    $('lon').value = c.longitude.toFixed(5);
    if (c.altitude != null) $('alt').value = Math.round(c.altitude);
    $('gpsStatus').textContent = `Position GPS obtenue (précision ± ${Math.round(c.accuracy)} m).`;
    saveSettings();
  } catch (e) {
    $('gpsStatus').innerHTML = `<span class="warn">GPS indisponible : ${escapeHtml(e.message || e)}. Activez la localisation ou saisissez vos coordonnées.</span>`;
  } finally {
    btn.disabled = false;
  }
}

// ------------------------------------------------------------ TLE
function tleAgeDays(t) {
  const e = new Ephemeris(t.l1, t.l2);
  return { epoch: e.epoch, age: (Date.now() - e.epoch.getTime()) / 86400000 };
}

function showTleStatus() {
  const t = loadCachedTle();
  if (!t) { $('tleStatus').textContent = 'Les éléments orbitaux de l\'ISS seront téléchargés au premier calcul.'; $('tleInfo').textContent = 'Aucun TLE en mémoire.'; return; }
  const { epoch, age } = tleAgeDays(t);
  const txt = `Éléments orbitaux ${escapeHtml(t.source)} du ${epoch.toLocaleString('fr-FR')} (âge ${fmt(age, 1)} j).`;
  $('tleStatus').innerHTML = txt;
  $('tleInfo').innerHTML = txt + `<br><code class="small">${escapeHtml(t.l1)}<br>${escapeHtml(t.l2)}</code>`;
}

async function getTle() {
  const cached = loadCachedTle();
  // on rafraîchit si les données ont plus de 6 h
  if (!cached || Date.now() - cached.fetched > 6 * 3600000) {
    try { return await fetchTle(); } catch (e) {
      if (cached) return cached;
      throw e;
    }
  }
  return cached;
}

// ------------------------------------------------------------ recherche
async function search() {
  const lat = parseFloat($('lat').value), lon = parseFloat($('lon').value);
  if (!isFinite(lat) || !isFinite(lon) || Math.abs(lat) > 90 || Math.abs(lon) > 180) {
    $('results').innerHTML = '<p class="empty warn">Indiquez d\'abord votre position (bouton GPS ou saisie manuelle).</p>';
    return;
  }
  const bodies = [];
  if ($('tSun').checked) bodies.push('sun');
  if ($('tMoon').checked) bodies.push('moon');
  if (!bodies.length) { $('results').innerHTML = '<p class="empty warn">Choisissez au moins le Soleil ou la Lune.</p>'; return; }
  saveSettings();
  const altM = parseFloat($('alt').value) || 0;
  const maxDistKm = parseFloat($('dist').value) || 50;
  const minAltDeg = parseFloat($('minAlt').value) || 0;

  const btn = $('btnSearch');
  btn.disabled = true;
  $('progress').classList.remove('hidden');
  const bar = $('progress').firstElementChild;
  bar.style.width = '2%';
  $('results').innerHTML = '<p class="empty">Téléchargement des éléments orbitaux…</p>';
  try {
    const tle = await getTle();
    showTleStatus();
    const eph = new Ephemeris(tle.l1, tle.l2);
    $('results').innerHTML = '<p class="empty">Calcul des passages de l\'ISS sur 15 jours…</p>';
    const startMs = Date.now() - 60000;
    const results = await findTransits(eph, { lat, lon, altM, startMs, days: DAYS, maxDistKm, bodies, minAltDeg }, (f) => { bar.style.width = `${Math.round(f * 100)}%`; });
    lastResults = results;
    lastObserver = { lat, lon, altM, maxDistKm, tleAge: (Date.now() - eph.epoch.getTime()) / 86400000 };
    renderResults();
  } catch (e) {
    $('results').innerHTML = `<p class="empty warn">${escapeHtml(e.message || e).replace(/\n/g, '<br>')}</p><p class="empty small">Vous pouvez coller un TLE manuellement dans les réglages (⚙).</p>`;
  } finally {
    btn.disabled = false;
    setTimeout(() => $('progress').classList.add('hidden'), 400);
  }
}

function renderResults() {
  const r = lastResults;
  const o = lastObserver;
  if (!r.length) {
    $('results').innerHTML = `<div class="res-head"><h2>Aucun transit</h2></div><p class="empty">Aucun transit de l'ISS devant ${$('tSun').checked && $('tMoon').checked ? 'le Soleil ou la Lune' : $('tSun').checked ? 'le Soleil' : 'la Lune'} à moins de ${o.maxDistKm} km de vous dans les ${DAYS} prochains jours.<br><br>Augmentez la distance maximale de déplacement ou réessayez dans quelques jours.</p>`;
    return;
  }
  const here = r.filter((e) => e.observer.sees).length;
  let html = `<div class="res-head"><h2>${r.length} transit${r.length > 1 ? 's' : ''} à moins de ${o.maxDistKm} km</h2><span class="muted small">${here ? here + ' visible' + (here > 1 ? 's' : '') + ' d\'ici' : ''}</span></div>`;
  r.forEach((e, idx) => {
    const badge = e.observer.sees
      ? '<span class="badge here">✅ Visible<br>d\'ici</span>'
      : `<span class="badge go">🚗 ${fmt(e.distKm, 1)} km<br>${compass(e.bearingFromObs)}</span>`;
    html += `<div class="event" data-idx="${idx}">
      <div class="ico ${e.body}">${bodyIcon(e.body)}</div>
      <div><div class="when">${fmtDate(e.time)}</div>
        <div class="sub">${fmtTime(e.time, false)} · ${bodyName(e.body)} à ${fmt(e.bodyAlt, 0)}° · durée ${fmt(e.durationS, 2)} s</div></div>
      ${badge}
    </div>`;
  });
  html += `<p class="muted small center">Âge des éléments orbitaux : ${fmt(o.tleAge, 1)} j. Recalculez la veille et le jour J pour affiner l'heure et la position.</p>`;
  $('results').innerHTML = html;
  $('results').querySelectorAll('.event').forEach((el) => el.addEventListener('click', () => showDetail(+el.dataset.idx)));
}

// ------------------------------------------------------------ détail
function fovSvg(inst, info, e) {
  // Simulation du champ : cadre du capteur, disque de l'astre, trajectoire de l'ISS
  const W = 320, H = Math.round(W * info.fovH / info.fovW);
  const sc = W / info.fovW; // px par degré
  const r = Math.max(2, (e.bodyDiamDeg / 2) * sc);
  const cx = W / 2, cy = H / 2;
  const a = e.motionAngle * Math.PI / 180;
  const dx = Math.sin(a), dy = -Math.cos(a);
  const L = Math.hypot(W, H);
  const issPx = Math.max(3, (e.issSizeArcsec / 3600) * sc);
  const col = e.body === 'sun' ? '#ffb43d' : '#d9dfee';
  return `<svg class="fov" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Simulation du champ de l'instrument">
    <rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" fill="#05070f" stroke="#2a3558"/>
    <circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" opacity="0.92"/>
    <line x1="${cx - dx * L}" y1="${cy - dy * L}" x2="${cx + dx * L}" y2="${cy + dy * L}" stroke="#5aa9ff" stroke-width="1.2" stroke-dasharray="5 4"/>
    <g transform="translate(${cx} ${cy}) rotate(${e.motionAngle})">
      <rect x="${-issPx / 2}" y="${-issPx / 6}" width="${issPx}" height="${issPx / 3}" fill="#000"/>
      <rect x="${-issPx / 10}" y="${-issPx / 2.5}" width="${issPx / 5}" height="${issPx / 1.25}" fill="#000"/>
    </g>
    <polygon points="${cx + dx * (r + 18)},${cy + dy * (r + 18)} ${cx + dx * (r + 8) - dy * 5},${cy + dy * (r + 8) + dx * 5} ${cx + dx * (r + 8) + dy * 5},${cy + dy * (r + 8) - dx * 5}" fill="#5aa9ff"/>
    <text x="6" y="14" fill="#98a3c2" font-size="10">zénith ↑</text>
  </svg>`;
}

function showDetail(idx) {
  const e = lastResults[idx];
  const o = lastObserver;
  const inst = currentInstrument();
  const info = instrumentInfo(inst, e);
  const isSun = e.body === 'sun';
  const c = e.center;
  const gmaps = `https://www.google.com/maps/dir/?api=1&destination=${c.lat.toFixed(6)},${c.lon.toFixed(6)}`;

  let where;
  if (e.observer.sees) {
    where = `<div class="callout ok"><b>✅ Le transit est visible depuis votre position.</b><br>
      Heure chez vous : <b>${fmtTime(e.observer.time)}</b>. L'ISS passera à ${fmt(e.observer.minSepDeg * 60, 1)}′ du centre du disque (rayon ≈ ${fmt(e.bodyDiamDeg * 30, 1)}′).
      Pour un passage plus central et plus long, rapprochez-vous de la ligne centrale (à ${fmt(e.distKm, 1)} km au ${compass(e.bearingFromObs)}).</div>`;
  } else {
    where = `<div class="callout go"><b>🚗 Déplacez-vous de ${fmt(e.distKm, 1)} km vers le ${compass(e.bearingFromObs)} (${fmt(e.bearingFromObs, 0)}°).</b><br>
      Point le plus proche sur la ligne centrale : <b>${c.lat.toFixed(5)}, ${c.lon.toFixed(5)}</b>.<br>
      Tout point situé dans la bande bleue de la carte convient (largeur ≈ ${fmt(2 * (e.halfWidthKm || 0), 1)} km) ; plus vous êtes proche de la ligne rouge, plus le passage est central et long.</div>`;
  }

  const tips = [];
  if (isSun) tips.push('<b>Filtre solaire certifié obligatoire</b> devant l\'objectif (ou filtre intégré de l\'instrument) — jamais d\'observation directe.');
  if (inst.smart) {
    tips.push(`Installez et mettez en station le ${escapeHtml(inst.name)} au moins 30 min avant, puis lancez le mode ${isSun ? 'Soleil' : 'Lune'} pour qu'il centre et suive l'astre.`);
    if (isSun && inst.solarFilter) tips.push('Activez le filtre solaire intégré de l\'instrument.');
    if (isSun && !inst.solarFilter) tips.push('Cet instrument nécessite un filtre solaire externe adapté pour viser le Soleil.');
    tips.push('Lancez l\'enregistrement <b>vidéo</b> 30 à 60 s avant l\'heure prévue et laissez tourner 30 s après : le transit est trop bref pour un déclenchement manuel.');
  } else {
    tips.push(`Réglez une vitesse d'obturation de <b>${fmtExposure(info.maxExposureS)}</b> ou plus rapide (flou de bougé ≤ 1 pixel), en augmentant les ISO / le gain si besoin.`);
    tips.push('Utilisez la rafale continue (ou la vidéo 4K / haute cadence) en démarrant 5 à 10 s avant l\'heure prévue.');
    tips.push('Faites la mise au point sur le bord du disque ou les cratères/taches, puis verrouillez-la.');
  }
  tips.push('Synchronisez l\'heure de votre téléphone et de l\'appareil sur l\'heure réseau / GPS.');
  if (o.tleAge > 2 || e.time - Date.now() > 3 * 86400000) tips.push('Les orbites de l\'ISS évoluent : <b>refaites le calcul la veille et quelques heures avant</b>, l\'heure et la ligne centrale peuvent se décaler.');

  const html = `
    <div class="hero"><div class="ico">${bodyIcon(e.body)}</div><div>
      <h2>Transit devant ${isSun ? 'le Soleil' : 'la Lune'}</h2>
      <p>${fmtDate(e.time)}</p>
      <div class="countdown" id="countdown"></div>
    </div></div>
    ${isSun ? '<div class="callout danger">⚠️ <b>Danger :</b> ne regardez jamais le Soleil sans filtre solaire certifié.</div>' : ''}
    <section class="card">
      <h2>Heure du transit sur la ligne centrale</h2>
      <div class="big-time">${fmtTime(e.time)}</div>
      <p class="muted small">Durée du passage : <b>${fmt(e.durationS, 2)} s</b> (au centre de la bande). Heure locale du téléphone.</p>
    </section>
    <section class="card">
      <h2>Où se placer</h2>
      ${where}
      <div id="map"></div>
      <div class="btn-row">
        <a class="btn primary" href="${gmaps}" target="_blank" rel="noopener">🧭 Itinéraire</a>
        <button class="btn" id="btnCopy">📋 Copier les coordonnées</button>
      </div>
      <p class="muted small">Ligne rouge : ligne centrale · bande bleue : zone où l'ISS passe devant le disque · cercle pointillé : votre rayon de déplacement.</p>
    </section>
    <section class="card">
      <h2>Pointage</h2>
      <dl class="kv">
        <dt>Hauteur ${isSun ? 'du Soleil' : 'de la Lune'}</dt><dd>${fmt(e.bodyAlt, 1)}°</dd>
        <dt>Azimut</dt><dd>${fmt(e.bodyAz, 1)}° (${compass(e.bodyAz)})</dd>
        <dt>Diamètre apparent</dt><dd>${fmt(e.bodyDiamDeg * 60, 1)}′</dd>
        ${e.moonPhase != null ? `<dt>Illumination de la Lune</dt><dd>${fmt(e.moonPhase * 100, 0)} %</dd>` : ''}
        <dt>Distance de l'ISS</dt><dd>${fmt(e.issRangeKm, 0)} km</dd>
        <dt>Taille apparente de l'ISS</dt><dd>${fmt(e.issSizeArcsec, 1)}″</dd>
        <dt>Vitesse angulaire de l'ISS</dt><dd>${fmt(e.issAngularSpeedDegS, 2)}°/s</dd>
        <dt>Direction de la ligne centrale</dt><dd>${e.trackBearing != null ? compass(e.trackBearing) + ' ↔ ' + compass(e.trackBearing + 180) : '–'}</dd>
        <dt>${isSun ? 'ISS' : 'Ciel'}</dt><dd>${isSun ? 'silhouette sombre' : e.sunAltAtCenter > -6 ? 'de jour / crépuscule' : 'de nuit'}${!isSun ? (e.issSunlit && e.sunAltAtCenter < -6 ? ', ISS éclairée' : ', silhouette') : ''}</dd>
      </dl>
    </section>
    <section class="card">
      <h2>Votre instrument : ${escapeHtml(inst.name)}</h2>
      <dl class="kv">
        <dt>Champ</dt><dd>${fmt(info.fovW, 2)}° × ${fmt(info.fovH, 2)}°</dd>
        <dt>Échantillonnage</dt><dd>${fmt(info.pixScaleArcsec, 2)}″/px</dd>
        <dt>${bodyName(e.body)} sur le capteur</dt><dd>${fmt(info.bodyPx, 0)} px ${info.fits ? '✅' : '⚠️ déborde'}</dd>
        <dt>ISS sur le capteur</dt><dd>${fmt(info.issPx, 0)} px</dd>
        <dt>Pose max (flou ≤ 1 px)</dt><dd>${fmtExposure(info.maxExposureS)}</dd>
        <dt>Traversée du champ</dt><dd>${fmt(info.crossFrameS, 2)} s</dd>
      </dl>
      ${fovSvg(inst, info, e)}
      <p class="muted small center">Simulation du champ (trajectoire de l'ISS en pointillés, flèche = sens du déplacement).</p>
    </section>
    <section class="card">
      <h2>Conseils</h2>
      <ul class="tips">${tips.map((t) => `<li>${t}</li>`).join('')}</ul>
    </section>`;
  $('detail').innerHTML = html;
  showView('viewDetail');
  window.scrollTo(0, 0);

  $('btnCopy').addEventListener('click', async () => {
    const txt = `${c.lat.toFixed(6)}, ${c.lon.toFixed(6)}`;
    try { await navigator.clipboard.writeText(txt); $('btnCopy').textContent = '✓ Copié'; } catch { prompt('Coordonnées :', txt); }
  });

  clearInterval(countdownTimer);
  const tick = () => { const el = $('countdown'); if (el) el.textContent = fmtDuration((e.time - Date.now()) / 1000); };
  tick();
  countdownTimer = setInterval(tick, 1000);

  drawMap(e, o);
}

function drawMap(e, o) {
  if (map) { map.remove(); map = null; }
  map = L.map('map', { zoomControl: true, attributionControl: true });
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 18,
    attribution: '© contributeurs OpenStreetMap',
  }).addTo(map);
  const line = e.track.map((p) => [p.lat, p.lon]);
  const hw = e.halfWidthKm || 0;
  const layers = [];
  if (line.length > 1 && hw > 0 && e.trackBearing != null) {
    const left = [], right = [];
    for (let i = 0; i < e.track.length; i++) {
      const p = e.track[i];
      const q = e.track[Math.min(i + 1, e.track.length - 1)], pr = e.track[Math.max(i - 1, 0)];
      const br = Math.atan2((q.lon - pr.lon) * Math.cos(p.lat * Math.PI / 180), q.lat - pr.lat) * 180 / Math.PI;
      const a = destinationPoint(p.lat, p.lon, br - 90, hw), b = destinationPoint(p.lat, p.lon, br + 90, hw);
      left.push([a.lat, a.lon]); right.push([b.lat, b.lon]);
    }
    layers.push(L.polygon([...left, ...right.reverse()], { color: '#3d7fe0', weight: 1, fillColor: '#5aa9ff', fillOpacity: 0.25 }).addTo(map));
  }
  if (line.length > 1) layers.push(L.polyline(line, { color: '#ff3b30', weight: 3 }).addTo(map));
  L.circle([o.lat, o.lon], { radius: o.maxDistKm * 1000, color: '#98a3c2', weight: 1, dashArray: '4 6', fill: false }).addTo(map);
  const me = L.circleMarker([o.lat, o.lon], { radius: 8, color: '#fff', weight: 2, fillColor: '#3ccf8e', fillOpacity: 1 }).addTo(map).bindPopup('Vous êtes ici');
  const tgt = L.circleMarker([e.center.lat, e.center.lon], { radius: 8, color: '#fff', weight: 2, fillColor: '#ff3b30', fillOpacity: 1 }).addTo(map)
    .bindPopup(`Point le plus proche sur la ligne centrale<br>${fmtTime(e.time)}`);
  L.polyline([[o.lat, o.lon], [e.center.lat, e.center.lon]], { color: '#3ccf8e', weight: 2, dashArray: '2 6' }).addTo(map);
  const bounds = L.latLngBounds([[o.lat, o.lon], [e.center.lat, e.center.lon]]);
  bounds.pad(0.6);
  map.fitBounds(bounds.pad(0.6), { maxZoom: 13 });
  if (e.distKm < 1) map.setView([o.lat, o.lon], 12);
  void me; void tgt; void layers;
  setTimeout(() => map && map.invalidateSize(), 150);
}

// ------------------------------------------------------------ navigation
function showView(id) {
  for (const v of ['viewMain', 'viewDetail', 'viewSettings']) $(v).classList.toggle('hidden', v !== id);
  if (id !== 'viewDetail') clearInterval(countdownTimer);
}

function setupBackButton() {
  if (!Capacitor.isNativePlatform()) return;
  import('@capacitor/app').then(({ App }) => {
    App.addListener('backButton', () => {
      if (!$('viewMain').classList.contains('hidden')) App.exitApp();
      else showView('viewMain');
    });
  }).catch(() => {});
}

// ------------------------------------------------------------ init
function init() {
  const s = loadSettings();
  fillInstruments(s.instrument);
  for (const k of ['lat', 'lon', 'alt', 'dist', 'barlow', 'cFocal', 'cPixel', 'cW', 'cH', 'minAlt']) if (s[k] != null && s[k] !== '') $(k).value = s[k];
  const ci = findInstrument('custom');
  if (!$('cFocal').value) { $('cFocal').value = ci.focalMm; $('cPixel').value = ci.pixelUm; $('cW').value = ci.sensorWmm; $('cH').value = ci.sensorHmm; }
  if (s.sun != null) $('tSun').checked = s.sun;
  if (s.moon != null) $('tMoon').checked = s.moon;
  $('distVal').textContent = $('dist').value;

  $('dist').addEventListener('input', () => { $('distVal').textContent = $('dist').value; });
  $('dist').addEventListener('change', saveSettings);
  for (const id of ['instrument', 'barlow', 'cFocal', 'cPixel', 'cW', 'cH']) $(id).addEventListener('input', () => { updateFovInfo(); saveSettings(); });
  for (const id of ['lat', 'lon', 'alt', 'tSun', 'tMoon', 'minAlt']) $(id).addEventListener('change', saveSettings);
  $('btnGps').addEventListener('click', locate);
  $('btnSearch').addEventListener('click', search);
  $('btnBack').addEventListener('click', () => showView('viewMain'));
  $('btnBack2').addEventListener('click', () => showView('viewMain'));
  $('btnSettings').addEventListener('click', () => { showTleStatus(); showView('viewSettings'); });
  $('btnTleRefresh').addEventListener('click', async () => {
    $('tleInfo').textContent = 'Téléchargement…';
    try { await fetchTle(); showTleStatus(); } catch (e) { $('tleInfo').innerHTML = `<span class="warn">${escapeHtml(e.message).replace(/\n/g, '<br>')}</span>`; }
  });
  $('btnTleManual').addEventListener('click', () => {
    const t = parseManualTle($('tleManual').value);
    if (!t) { $('tleInfo').innerHTML = '<span class="warn">TLE non reconnu : collez les deux lignes commençant par « 1 » et « 2 ».</span>'; return; }
    try { new Ephemeris(t.l1, t.l2); } catch (e) { $('tleInfo').innerHTML = `<span class="warn">${escapeHtml(e.message)}</span>`; return; }
    saveTle(t, 'saisie manuelle');
    showTleStatus();
  });
  updateFovInfo();
  showTleStatus();
  setupBackButton();
  // première ouverture : géolocalisation automatique
  if (!s.lat) locate();
}

init();
