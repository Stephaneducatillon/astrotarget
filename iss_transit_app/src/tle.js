// Récupération des éléments orbitaux (TLE) de l'ISS, avec cache local.
const KEY = 'isstransit.tle';
const SOURCES = [
  { name: 'CelesTrak', url: 'https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE', type: 'tle' },
  { name: 'ARISS', url: 'https://live.ariss.org/iss.txt', type: 'tle' },
  { name: 'TLE API', url: 'https://tle.ivanstanojevic.me/api/tle/25544', type: 'json' },
];

function parseTle(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (let i = 0; i < lines.length - 1; i++) {
    if (lines[i].startsWith('1 25544') && lines[i + 1].startsWith('2 25544')) return { l1: lines[i], l2: lines[i + 1] };
  }
  for (let i = 0; i < lines.length - 1; i++) {
    if (lines[i].startsWith('1 ') && lines[i + 1].startsWith('2 ')) return { l1: lines[i], l2: lines[i + 1] };
  }
  return null;
}

export function loadCachedTle() {
  try { return JSON.parse(localStorage.getItem(KEY)) || null; } catch { return null; }
}

export function saveTle(tle, source) {
  const rec = { ...tle, source, fetched: Date.now() };
  try { localStorage.setItem(KEY, JSON.stringify(rec)); } catch { /* stockage indisponible */ }
  return rec;
}

export function parseManualTle(text) { return parseTle(text); }

export async function fetchTle() {
  const errors = [];
  for (const s of SOURCES) {
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 12000);
      const r = await fetch(s.url, { signal: ctrl.signal, cache: 'no-store' });
      clearTimeout(timer);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      let tle;
      if (s.type === 'json') { const j = await r.json(); tle = j.line1 && j.line2 ? { l1: j.line1, l2: j.line2 } : null; }
      else tle = parseTle(await r.text());
      if (!tle) throw new Error('format inattendu');
      return saveTle(tle, s.name);
    } catch (e) {
      errors.push(`${s.name} : ${e.message || e}`);
    }
  }
  throw new Error('Impossible de télécharger les éléments orbitaux.\n' + errors.join('\n'));
}
