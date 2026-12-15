// Cartes du ciel dessinées sur <canvas> :
//  - horizon(...) : tout le ciel visible depuis le lieu (zénith au centre, horizon sur le bord, nord en haut, est à gauche) ;
//  - field(...)   : carte de champ centrée sur une étoile (projection gnomonique, nord en haut, est à gauche).
// Positions J2000 sans précession : l'écart (≈ 0,4°) est invisible à ces échelles.
(function () {
  'use strict';
  const D2R = Math.PI / 180;
  let conLabels = null;

  function colors() {
    const css = getComputedStyle(document.documentElement);
    const c = (v) => css.getPropertyValue(v).trim();
    return { bg: c('--surface-2'), sky: c('--bg'), grid: c('--grid'), text: c('--text'), text2: c('--text-2'), muted: c('--muted'), star: c('--text'), variable: c('--series-1'), hl: c('--series-2'), moon: c('--series-4') };
  }

  // Prépare le canvas à la taille de son conteneur (écrans haute densité compris)
  function setup(canvas, aspect) {
    const w = Math.max(200, canvas.parentElement.clientWidth);
    const h = Math.round(w * aspect);
    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  const starRadius = (mag) => Math.max(0.7, 3.4 - 0.55 * mag);

  // Position moyenne des variables de chaque constellation, pour placer son nom
  function constellationLabels() {
    if (conLabels) return conLabels;
    const acc = {};
    for (const s of Catalog.load()) {
      if (!s.con) continue;
      const a = acc[s.con] || (acc[s.con] = { x: 0, y: 0, z: 0 });
      a.x += Math.cos(s.dec * D2R) * Math.cos(s.ra * D2R); a.y += Math.cos(s.dec * D2R) * Math.sin(s.ra * D2R); a.z += Math.sin(s.dec * D2R);
    }
    conLabels = Object.entries(acc).map(([con, a]) => {
      const r = Math.hypot(a.x, a.y, a.z);
      return { con, ra: (Math.atan2(a.y, a.x) / D2R + 360) % 360, dec: Math.asin(a.z / r) / D2R };
    });
    return conLabels;
  }

  function attachPicking(canvas, hits, onPick) {
    canvas.onclick = (e) => {
      if (!onPick) return;
      const r = canvas.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      let best = null, bd = 14 * 14;
      for (const h of hits) { const d = (h.x - x) ** 2 + (h.y - y) ** 2; if (d < bd) { bd = d; best = h; } }
      if (best) onPick(best.s);
    };
    canvas.style.cursor = onPick ? 'pointer' : 'default';
  }

  function label(ctx, text, x, y, color, font, align) {
    ctx.font = font; ctx.fillStyle = color; ctx.textAlign = align || 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(text, x, y);
  }

  // ── Carte de tout le ciel ───────────────────────────────────────────────
  // opts : { lat, lon, jd, points: [{ s }], highlight: étoile|null, onPick }
  function horizon(canvas, opts) {
    const col = colors();
    const { ctx, w, h } = setup(canvas, 1);
    const cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 22;
    const lst = Astro.lst(opts.jd, opts.lon);
    // projection stéréographique : l'horizon est le cercle de rayon R
    const proj = (alt, az) => {
      const r = R * Math.tan((90 - alt) * D2R / 2);
      return { x: cx - r * Math.sin(az * D2R), y: cy - r * Math.cos(az * D2R) };
    };
    const toHz = (ra, dec) => Astro.altAzFromHa(lst - ra, dec, opts.lat);

    ctx.fillStyle = col.bg; ctx.fillRect(0, 0, w, h);
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.fillStyle = col.sky; ctx.fill();
    // cercles de hauteur 30° et 60°, méridien et premier vertical
    ctx.strokeStyle = col.grid; ctx.lineWidth = 1;
    for (const alt of [30, 60]) { ctx.beginPath(); ctx.arc(cx, cy, R * Math.tan((90 - alt) * D2R / 2), 0, 2 * Math.PI); ctx.stroke(); }
    ctx.beginPath(); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.strokeStyle = col.muted; ctx.stroke();
    label(ctx, '30°', cx + 3, cy - R * Math.tan(30 * D2R) - 6, col.muted, '10px system-ui');
    label(ctx, '60°', cx + 3, cy - R * Math.tan(15 * D2R) - 6, col.muted, '10px system-ui');
    const card = [['N', 0, -1], ['E', -1, 0], ['S', 0, 1], ['O', 1, 0]];
    for (const [t, dx, dy] of card) label(ctx, t, cx + dx * (R + 11), cy + dy * (R + 11), col.text2, 'bold 13px system-ui', 'center');

    // noms des constellations
    for (const c of constellationLabels()) {
      const hz = toHz(c.ra, c.dec);
      if (hz.alt < 5) continue;
      const p = proj(hz.alt, hz.az);
      label(ctx, c.con, p.x, p.y, col.muted, '10px system-ui', 'center');
    }
    // étoiles brillantes
    ctx.fillStyle = col.star;
    for (const [ra, dec, mag, name] of window.BRIGHT_STARS || []) {
      const hz = toHz(ra, dec);
      if (hz.alt < 0) continue;
      const p = proj(hz.alt, hz.az);
      ctx.globalAlpha = mag < 3 ? 0.9 : 0.55;
      ctx.beginPath(); ctx.arc(p.x, p.y, starRadius(mag), 0, 2 * Math.PI); ctx.fill();
      if (name) { ctx.globalAlpha = 0.8; label(ctx, name, p.x + 5, p.y - 6, col.text2, '10px system-ui'); ctx.fillStyle = col.star; }
    }
    ctx.globalAlpha = 1;

    // Lune
    const m = Astro.moonAltAz(opts.jd, opts.lat, opts.lon);
    if (m.alt > 0) {
      const p = proj(m.alt, m.az);
      ctx.beginPath(); ctx.arc(p.x, p.y, 7, 0, 2 * Math.PI); ctx.fillStyle = col.moon; ctx.fill();
      label(ctx, `Lune ${Math.round(m.illum * 100)} %`, p.x + 10, p.y, col.text2, '11px system-ui');
    }

    // variables de la liste
    const hits = [];
    ctx.fillStyle = col.variable;
    for (const { s } of opts.points || []) {
      const hz = toHz(s.ra, s.dec);
      if (hz.alt < 0) continue;
      const p = proj(hz.alt, hz.az);
      ctx.beginPath(); ctx.arc(p.x, p.y, 2.2, 0, 2 * Math.PI); ctx.fill();
      hits.push({ x: p.x, y: p.y, s });
    }

    // étoile sélectionnée
    let note = '';
    if (opts.highlight) {
      const s = opts.highlight, hz = toHz(s.ra, s.dec);
      if (hz.alt >= 0) {
        const p = proj(hz.alt, hz.az);
        ctx.strokeStyle = col.hl; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.arc(p.x, p.y, 10, 0, 2 * Math.PI); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(p.x - 17, p.y); ctx.lineTo(p.x - 12, p.y); ctx.moveTo(p.x + 12, p.y); ctx.lineTo(p.x + 17, p.y);
        ctx.moveTo(p.x, p.y - 17); ctx.lineTo(p.x, p.y - 12); ctx.moveTo(p.x, p.y + 12); ctx.lineTo(p.x, p.y + 17); ctx.stroke();
        ctx.font = 'bold 13px system-ui';
        const tw = ctx.measureText(s.name).width;
        const lx = p.x + 20 + tw > w - 4 ? p.x - 20 - tw : p.x + 20;
        label(ctx, s.name, lx, p.y - 12, col.text, 'bold 13px system-ui');
        hits.push({ x: p.x, y: p.y, s });
      } else note = `${s.name} est sous l'horizon à cette heure.`;
    }
    attachPicking(canvas, hits, opts.onPick);
    return { note };
  }

  // ── Carte de champ autour d'une étoile ─────────────────────────────────
  // opts : { star, fov (degrés), onPick }
  function field(canvas, opts) {
    const col = colors();
    const { ctx, w, h } = setup(canvas, 0.75);
    const c = opts.star, fov = opts.fov || 20;
    const scale = Math.min(w, h) / 2 / Math.tan(fov / 2 * D2R);
    const sd0 = Math.sin(c.dec * D2R), cd0 = Math.cos(c.dec * D2R);
    // projection gnomonique, est à gauche (vue du ciel à l'œil nu)
    const proj = (ra, dec) => {
      const da = (ra - c.ra) * D2R, sd = Math.sin(dec * D2R), cd = Math.cos(dec * D2R);
      const cosc = sd0 * sd + cd0 * cd * Math.cos(da);
      if (cosc <= 0.2) return null;
      const x = cd * Math.sin(da) / cosc, y = (cd0 * sd - sd0 * cd * Math.cos(da)) / cosc;
      const px = w / 2 - x * scale, py = h / 2 - y * scale;
      return px < -10 || px > w + 10 || py < -10 || py > h + 10 ? null : { x: px, y: py };
    };

    ctx.fillStyle = col.sky; ctx.fillRect(0, 0, w, h);
    // grille AD / Déc
    ctx.strokeStyle = col.grid; ctx.lineWidth = 1;
    const decStep = fov > 30 ? 10 : 5, raStep = Math.abs(c.dec) > 70 ? 30 : decStep;
    for (let d = Math.ceil((c.dec - fov) / decStep) * decStep; d <= c.dec + fov; d += decStep) {
      ctx.beginPath(); let started = false;
      for (let a = c.ra - 180; a <= c.ra + 180; a += 1) {
        const p = proj(a, Math.max(-89.9, Math.min(89.9, d)));
        if (!p) { started = false; continue; }
        if (started) ctx.lineTo(p.x, p.y); else { ctx.moveTo(p.x, p.y); started = true; }
      }
      ctx.stroke();
    }
    for (let a = Math.floor(c.ra / raStep) * raStep - 180; a <= c.ra + 180; a += raStep) {
      ctx.beginPath(); let started = false;
      for (let d = -89; d <= 89; d += 0.5) {
        const p = proj(a, d);
        if (!p) { started = false; continue; }
        if (started) ctx.lineTo(p.x, p.y); else { ctx.moveTo(p.x, p.y); started = true; }
      }
      ctx.stroke();
    }
    // étoiles brillantes
    ctx.fillStyle = col.star;
    for (const [ra, dec, mag, name] of window.BRIGHT_STARS || []) {
      const p = proj(ra, dec);
      if (!p) continue;
      ctx.beginPath(); ctx.arc(p.x, p.y, starRadius(mag) + 0.6, 0, 2 * Math.PI); ctx.fill();
      if (name) { label(ctx, name, p.x + 6, p.y - 6, col.text2, '10px system-ui'); ctx.fillStyle = col.star; }
    }
    // variables voisines (les plus brillantes, pour ne pas surcharger)
    const hits = [], magLim = fov > 30 ? 7 : 9;
    for (const s of Catalog.load()) {
      if (s.max > magLim || s === c) continue;
      const p = proj(s.ra, s.dec);
      if (!p) continue;
      ctx.beginPath(); ctx.arc(p.x, p.y, 3, 0, 2 * Math.PI); ctx.strokeStyle = col.variable; ctx.lineWidth = 1.5; ctx.stroke();
      if (s.max < magLim - 2) label(ctx, s.name, p.x + 5, p.y + 8, col.muted, '10px system-ui');
      hits.push({ x: p.x, y: p.y, s });
    }
    // cible
    const p = { x: w / 2, y: h / 2 };
    ctx.strokeStyle = col.hl; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(p.x, p.y, 10, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(p.x - 18, p.y); ctx.lineTo(p.x - 12, p.y); ctx.moveTo(p.x + 12, p.y); ctx.lineTo(p.x + 18, p.y);
    ctx.moveTo(p.x, p.y - 18); ctx.lineTo(p.x, p.y - 12); ctx.moveTo(p.x, p.y + 12); ctx.lineTo(p.x, p.y + 18); ctx.stroke();
    label(ctx, c.name, p.x + 20, p.y - 12, col.text, 'bold 13px system-ui');
    // orientation et échelle
    label(ctx, 'N', w / 2, 10, col.text2, 'bold 12px system-ui', 'center');
    label(ctx, 'E', 8, h / 2, col.text2, 'bold 12px system-ui', 'left');
    const deg5 = Math.tan(5 * D2R) * scale;
    ctx.strokeStyle = col.text2; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(w - 12 - deg5, h - 12); ctx.lineTo(w - 12, h - 12); ctx.stroke();
    label(ctx, '5°', w - 12 - deg5 / 2, h - 22, col.text2, '11px system-ui', 'center');
    attachPicking(canvas, hits, opts.onPick);
  }

  window.SkyMap = { horizon, field };
})();
