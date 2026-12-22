{
const A = Astro, { RAD } = A;
const $ = id => document.getElementById(id);
const fond = $('fond'), ciel = $('ciel'), ctx = ciel.getContext('2d');
const tactile = matchMedia('(pointer:coarse)').matches && 'DeviceOrientationEvent' in window;
const sobre = matchMedia('(prefers-reduced-motion:reduce)').matches;
const borne = (x, a, b) => Math.max(a, Math.min(b, x));
const lire = (cle, defaut) => { try { return JSON.parse(localStorage.getItem('planetarium.' + cle)) ?? defaut; } catch { return defaut; } };
const ecrire = (cle, v) => { try { localStorage.setItem('planetarium.' + cle, JSON.stringify(v)); } catch { /* stockage indisponible */ } };

// ── Catalogues ──────────────────────────────────────────────────────────────
const VILLES = `Paris 48.857 2.352|Marseille 43.296 5.37|Lyon 45.764 4.836|Toulouse 43.605 1.444|Nice 43.71 7.262|Nantes 47.218 -1.554|Montpellier 43.611 3.877|Strasbourg 48.573 7.752|Bordeaux 44.838 -0.579|Lille 50.629 3.057|Rennes 48.117 -1.678|Reims 49.258 4.032|Le Havre 49.494 0.108|Saint-Étienne 45.44 4.387|Toulon 43.125 5.931|Grenoble 45.188 5.724|Dijon 47.322 5.041|Angers 47.478 -0.563|Nîmes 43.837 4.36|Clermont-Ferrand 45.777 3.087|Brest 48.39 -4.486|Tours 47.394 0.685|Limoges 45.834 1.262|Metz 49.119 6.176|Besançon 47.238 6.024|Perpignan 42.689 2.895|Orléans 47.903 1.909|Rouen 49.443 1.1|Caen 49.183 -0.371|Nancy 48.692 6.184|Poitiers 46.58 0.34|La Rochelle 46.16 -1.151|Pau 43.295 -0.371|Annecy 45.899 6.129|Ajaccio 41.919 8.739|Bastia 42.697 9.451|Pic du Midi 42.937 0.143|Saint-Denis (La Réunion) -20.882 55.45|Fort-de-France 14.604 -61.067|Pointe-à-Pitre 16.241 -61.533|Cayenne 4.922 -52.313|Mamoudzou -12.781 45.228|Nouméa -22.276 166.458|Papeete -17.535 -149.57|Bruxelles 50.85 4.352|Liège 50.633 5.568|Luxembourg 49.612 6.13|Genève 46.204 6.143|Lausanne 46.52 6.633|Zurich 47.377 8.541|Montréal 45.502 -73.567|Québec 46.813 -71.208|Alger 36.754 3.059|Tunis 36.806 10.182|Casablanca 33.573 -7.59|Dakar 14.716 -17.467|Abidjan 5.36 -4.008|Bamako 12.639 -8.003|Kinshasa -4.442 15.266|Douala 4.051 9.768|Antananarivo -18.879 47.508|Londres 51.507 -0.128|Madrid 40.417 -3.704|Barcelone 41.385 2.173|Lisbonne 38.722 -9.139|Rome 41.903 12.496|Berlin 52.52 13.405|Amsterdam 52.368 4.904|Vienne 48.208 16.374|Athènes 37.984 23.728|Stockholm 59.329 18.069|Reykjavik 64.147 -21.943|Istanbul 41.008 28.978|Le Caire 30.044 31.236|Le Cap -33.925 18.424|Nairobi -1.292 36.822|New York 40.713 -74.006|Los Angeles 34.052 -118.244|Mexico 19.433 -99.133|Bogota 4.711 -74.072|Rio de Janeiro -22.907 -43.173|Buenos Aires -34.604 -58.382|Santiago -33.449 -70.669|Dubaï 25.205 55.271|New Delhi 28.614 77.209|Bangkok 13.756 100.502|Singapour 1.352 103.82|Pékin 39.904 116.407|Tokyo 35.676 139.65|Sydney -33.869 151.209|Auckland -36.848 174.763`
  .split('|').map(s => { const m = s.match(/^(.*) (-?[\d.]+) (-?[\d.]+)$/); return { nom: m[1], lat: +m[2], lon: +m[3] }; });

const TEINTES = ['#a8c3ff', '#c3d6ff', '#e4ecff', '#fff8ee', '#ffeccf', '#ffd6a6', '#ffbe8a'];
const teinte = bv => bv < -0.1 ? 0 : bv < 0.15 ? 1 : bv < 0.4 ? 2 : bv < 0.65 ? 3 : bv < 0.95 ? 4 : bv < 1.35 ? 5 : 6;
const nomConst = {};
for (const c of DONNEES.constellations) nomConst[c[0]] = c[1];

const etoiles = DONNEES.etoiles.map(([ra, dec, mag, bv, con, des, nom]) => ({
  v: A.vec(ra, dec), mag, t: teinte(bv), con, nom: nom || '', des: des || '', genre: 'etoile' }));
const constellations = DONNEES.constellations.map(([id, nom, rang, ra, dec, seg]) => ({
  id, nom, rang, v: A.vec(ra, dec), seg: seg.map(s => s.map(([x, y]) => A.vec(x, y))), genre: 'constellation' }));
const messier = DONNEES.messier.map(([code, type, ra, dec, mag, nom]) => ({
  code, type, nom: nom || code, v: A.vec(ra, dec), mag, genre: 'messier' }));
const TYPES = { 'Amas ouv.': 'Amas ouvert', 'Amas glob.': 'Amas globulaire', 'Etoile dbl.': 'Étoile double' };
const COUL = { Soleil: '#fff1c4', Lune: '#eceee8', Mercure: '#d8c8b4', 'Vénus': '#fff6da', Mars: '#ff9a6b', Jupiter: '#ffe3bd', Saturne: '#f3dba0', Uranus: '#a9e6e6', Neptune: '#8fb2ff' };
const planetes = Object.keys(COUL).map(nom => ({ nom, genre: 'corps' }));

// ── État ────────────────────────────────────────────────────────────────────
let lieu = lire('lieu', null);
const lieuConnu = !!lieu;
lieu ||= VILLES[0];
const calques = { lignes: true, noms: true, etoiles: true, voie: true, messier: true, grille: false, sol: true, jour: false, rouge: false, ...lire('calques', {}) };
let instant = Date.now(), direct = true, defile = false;
let L = 1, H = 1, dpr = 1, ech = 1;
const vue = { az: 180, alt: 28, fov: innerWidth < innerHeight ? 75 : 85 };
let axes, mat, versVue, astres, sale = true, choix = null, vol = null;
const capteur = { actif: false, axes: null, recal: 0, boussole: null, absolu: false, calibre: false, dernier: 0 };

function axesVue() {
  if (capteur.actif && capteur.axes) return capteur.axes;
  const { az, alt } = vue;
  return { droite: [A.cos(az), -A.sin(az), 0], haut: [-A.sin(alt) * A.sin(az), -A.sin(alt) * A.cos(az), A.cos(alt)], avant: A.direction(az, alt) };
}
function calculerCiel() {
  mat = A.versHorizon(instant, lieu.lat, lieu.lon);
  astres = A.corps(instant);
  for (const p of planetes) {
    Object.assign(p, astres[p.nom]);
    p.h = A.local(mat, p.v, p.km);
  }
  sale = true;
}
const local = o => o.genre === 'corps' ? o.h : A.mulV(mat, o.v);

// ── Projection stéréographique ──────────────────────────────────────────────
function projeter(h) { // direction locale → pixels, ou null si trop loin derrière
  const f = A.dot(axes.avant, h);
  if (f < -0.6) return null;
  const k = 2 * ech / (1 + f);
  return [L / 2 + A.dot(axes.droite, h) * k, H / 2 - A.dot(axes.haut, h) * k, f];
}
// Relief discret de l'horizon, en degrés (même formule dans le shader)
const relief = az => Math.max(0, .55 + .5 * A.sin(3 * az + 57) + .3 * A.sin(7 * az + 120) + .16 * A.sin(17 * az) + .08 * A.sin(41 * az));
const cache = h => {
  if (!calques.sol || h[2] > 0.03) return false;
  const p = A.altAz(h); return p.alt < relief(p.az);
};

// ── Fond (WebGL) : dégradé du ciel, Voie lactée, sol ────────────────────────
const gl = fond.getContext('webgl', { antialias: false, alpha: true });
let u = null;
function preparerFond() {
  if (!gl) return;
  const vs = 'attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}';
  const fs = `precision highp float;
uniform vec2 taille;uniform float ech,voie,sol,jour;uniform vec3 D,U,F,soleil;uniform mat3 eq;uniform sampler2D carte;
float s(float d){return sin(radians(d));}
float bruit(vec2 p){return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453);}
void main(){
 vec2 q=(gl_FragCoord.xy-.5*taille)/ech;float r=dot(q,q)*.25;
 vec3 v=normalize((D*q.x+U*q.y+F*(1.-r))/(1.+r));
 float alt=degrees(asin(clamp(v.z,-1.,1.))),az=degrees(atan(v.x,v.y));
 float h=clamp(v.z,0.,1.);
 vec3 c=mix(vec3(.072,.150,.178),vec3(.018,.040,.062),pow(h,.42));
 vec3 e=eq*v;
 float m=texture2D(carte,vec2(atan(e.y,e.x)/6.2831853,.5-asin(clamp(e.z,-1.,1.))/3.14159265)).r;
 float nuit=jour>.5?1.-smoothstep(-16.,-6.,degrees(asin(clamp(soleil.z,-1.,1.)))):1.;
 c+=nuit*voie*vec3(.40,.43,.47)*pow(m,1.25)*(sol>.5?smoothstep(-2.,16.,alt):1.);
 if(jour>.5){
  float sa=degrees(asin(clamp(soleil.z,-1.,1.))),g=max(0.,dot(v,soleil));
  float t=smoothstep(-18.,-2.,sa),d=smoothstep(-7.,8.,sa);
  c+=t*(1.-d)*vec3(.85,.36,.16)*pow(1.-h,7.)*(.25+.75*g*g);
  c=mix(c,mix(vec3(.60,.76,.84),vec3(.13,.36,.60),pow(h,.55))+vec3(.5,.45,.35)*pow(g,60.),d);
 }
 if(sol>.5){
  float b=max(0.,.55+.5*s(3.*az+57.)+.3*s(7.*az+120.)+.16*s(17.*az)+.08*s(41.*az));
  float px=degrees(1./ech);
  vec3 t=mix(vec3(.022,.034,.034),vec3(.008,.013,.014),smoothstep(0.,-40.,alt));
  if(jour>.5)t*=1.+5.*smoothstep(-6.,10.,degrees(asin(clamp(soleil.z,-1.,1.))));
  c=mix(t,c,smoothstep(b-px,b+px,alt));
 }
 gl_FragColor=vec4(c+(bruit(gl_FragCoord.xy)-.5)/255.,1.);
}`;
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src); gl.compileShader(sh); gl.attachShader(prog, sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(sh));
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
  gl.useProgram(prog);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.bindAttribLocation(prog, 0, 'p');
  gl.vertexAttribPointer(gl.getAttribLocation(prog, 'p'), 2, gl.FLOAT, false, 0, 0);
  u = {};
  for (const n of ['taille', 'ech', 'voie', 'sol', 'jour', 'D', 'U', 'F', 'soleil', 'eq']) u[n] = gl.getUniformLocation(prog, n);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, 1, 1, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, new Uint8Array([0]));
  const img = new Image();
  img.onload = () => {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, gl.LUMINANCE, gl.UNSIGNED_BYTE, img);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    sale = true;
  };
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  img.src = DONNEES.voieLactee;
}
function dessinerFond() {
  if (!u) return;
  gl.viewport(0, 0, fond.width, fond.height);
  gl.uniform2f(u.taille, fond.width, fond.height);
  gl.uniform1f(u.ech, ech * fond.width / L);
  gl.uniform1f(u.voie, calques.voie ? 1 : 0);
  gl.uniform1f(u.sol, calques.sol ? 1 : 0);
  gl.uniform1f(u.jour, calques.jour ? 1 : 0);
  gl.uniform3fv(u.D, axes.droite); gl.uniform3fv(u.U, axes.haut); gl.uniform3fv(u.F, axes.avant);
  gl.uniform3fv(u.soleil, planetes[0].h);
  gl.uniformMatrix3fv(u.eq, false, mat); // rangée par lignes lue par colonnes = transposée = horizon → J2000
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// ── Dessin des astres ───────────────────────────────────────────────────────
const halo = c => {
  const k = document.createElement('canvas'); k.width = k.height = 64;
  const x = k.getContext('2d'), g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, '#fff'); g.addColorStop(.16, '#fff'); g.addColorStop(.26, c); g.addColorStop(.34, c + '55'); g.addColorStop(1, c + '00');
  x.fillStyle = g; x.fillRect(0, 0, 64, 64); return k;
};
const HALOS = TEINTES.map(halo), HALOS_P = Object.fromEntries(Object.entries(COUL).map(([n, c]) => [n, halo(c)]));

let boites = [], visibles = [];
function etiquette(txt, x, y, { police = '500 14px "Alegreya Sans",sans-serif', couleur = '#c9d8d8', centre = false, force = false } = {}) {
  ctx.font = police;
  const w = ctx.measureText(txt).width, g = centre ? x - w / 2 : x;
  const b = [g - 3, y - 13, g + w + 3, y + 5];
  if (!force && boites.some(o => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1])) return;
  boites.push(b);
  ctx.fillStyle = couleur; ctx.fillText(txt, g, y);
}
function tracer(points, dejaLocal) {
  let avant = null;
  for (const p of points) {
    const h = dejaLocal ? p : A.mulV(mat, p);
    const q = !dejaLocal && cache(h) ? null : projeter(h);
    if (q && avant && Math.abs(q[0] - avant[0]) + Math.abs(q[1] - avant[1]) < 3 * (L + H)) { ctx.moveTo(avant[0], avant[1]); ctx.lineTo(q[0], q[1]); }
    avant = q;
  }
}
function dessinerLune(p, x, y) {
  const r = Math.max(11, 0.26 * RAD * ech), so = planetes[0].h;
  // direction à l'écran du bord éclairé : un petit pas de la Lune vers le Soleil
  const t = A.unit(p.h.map((c, i) => c + (so[i] - A.dot(p.h, so) * c) * .02)), q = projeter(t);
  const ang = q ? Math.atan2(q[1] - y, q[0] - x) : 0;
  ctx.save(); ctx.translate(x, y);
  const g = ctx.createRadialGradient(0, 0, r, 0, 0, r * 4);
  g.addColorStop(0, `rgba(220,232,235,${.28 * p.phase + .04})`); g.addColorStop(1, 'rgba(220,232,235,0)');
  ctx.fillStyle = g; ctx.beginPath(); ctx.arc(0, 0, r * 4, 0, 7); ctx.fill();
  ctx.rotate(ang);
  ctx.fillStyle = '#26363b'; ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill();
  ctx.fillStyle = COUL.Lune; ctx.beginPath(); ctx.arc(0, 0, r, -Math.PI / 2, Math.PI / 2);
  const c = 1 - 2 * p.phase; // terminateur : demi-ellipse
  ctx.ellipse(0, 0, Math.abs(c) * r, r, 0, Math.PI / 2, -Math.PI / 2, c > 0); ctx.fill();
  ctx.restore();
  return r;
}
function dessiner() {
  axes = axesVue();
  ech = Math.max(L, H) / 4 / Math.tan(vue.fov * RAD / 4);
  dessinerFond();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, L, H);
  boites = []; visibles = [];
  const jourAlt = A.altAz(planetes[0].h).alt;
  const limite = Math.min(6.1, 7.6 - vue.fov / 45, calques.jour ? 6 - Math.max(0, jourAlt + 14) * .6 : 9);
  const bord = 40, dedans = q => q && q[0] > -bord && q[0] < L + bord && q[1] > -bord && q[1] < H + bord;

  if (calques.grille) {
    ctx.strokeStyle = 'rgba(150,200,205,.17)'; ctx.lineWidth = 1; ctx.beginPath();
    for (let a = 0; a < 360; a += 30) { const l = []; for (let h = -90; h <= 90; h += 5) l.push(A.direction(a, h)); tracer(l, true); }
    for (let h = -60; h <= 80; h += 20) { const l = []; for (let a = 0; a <= 360; a += 5) l.push(A.direction(a, h)); tracer(l, true); }
    ctx.stroke();
    for (let h = 20; h <= 80; h += 20) { const q = projeter(A.direction(Math.round(A.altAz(axes.avant).az / 30) * 30, h)); if (dedans(q)) etiquette(h + '°', q[0] + 4, q[1] - 4, { couleur: '#7fa3a6' }); }
  }
  if (calques.lignes) {
    ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(140,190,205,.38)'; ctx.beginPath();
    for (const c of constellations) if (c !== choix) c.seg.forEach(s => tracer(s));
    ctx.stroke();
  }
  if (choix?.genre === 'constellation') {
    ctx.lineWidth = 2; ctx.strokeStyle = '#ff8a73'; ctx.beginPath(); choix.seg.forEach(s => tracer(s)); ctx.stroke();
  }

  // Étoiles : une seule matrice J2000 → écran pour tout le catalogue
  versVue = A.mul([...axes.droite, ...axes.haut, ...axes.avant], mat);
  const m = versVue, z = mat, noms = [];
  const zoom = borne(Math.pow(75 / vue.fov, .35), .8, 2);
  for (const e of etoiles) {
    if (e.mag > limite) break; // triées par éclat
    const v = e.v, f = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
    if (f < -.5) continue;
    const k = 2 * ech / (1 + f);
    const x = L / 2 + (m[0] * v[0] + m[1] * v[1] + m[2] * v[2]) * k;
    const y = H / 2 - (m[3] * v[0] + m[4] * v[1] + m[5] * v[2]) * k;
    if (x < -20 || x > L + 20 || y < -20 || y > H + 20) continue;
    const up = z[6] * v[0] + z[7] * v[1] + z[8] * v[2];
    if (up < .03 && cache(A.mulV(z, v))) continue;
    const eclat = limite - e.mag, r = (.6 + Math.pow(eclat, 1.2) * .32) * zoom;
    if (r > 1.25) { const d = r * 6; ctx.globalAlpha = 1; ctx.drawImage(HALOS[e.t], x - d / 2, y - d / 2, d, d); }
    else { ctx.globalAlpha = borne(.45 + eclat * .4, .4, 1); ctx.fillStyle = TEINTES[e.t]; ctx.fillRect(x - r, y - r, 2 * r, 2 * r); }
    visibles.push([x, y, e, r]);
    if (e.nom && e.mag < (vue.fov > 70 ? 1.7 : vue.fov > 40 ? 2.7 : 5)) noms.push([e, x, y, r]);
  }
  ctx.globalAlpha = 1;

  // Soleil, Lune, planètes (du plus lointain au plus proche : Lune en dernier)
  for (const p of [...planetes].sort((a, b) => (a.nom === 'Lune') - (b.nom === 'Lune'))) {
    const q = projeter(p.h);
    if (!dedans(q) || cache(p.h)) continue;
    if (p.mag > 7 && vue.fov > 60 && p !== choix) continue; // Neptune : seulement en zoomant
    let r;
    if (p.nom === 'Lune') r = dessinerLune(p, q[0], q[1]);
    else {
      r = p.nom === 'Soleil' ? Math.max(14, .27 * RAD * ech) : borne(5.2 - p.mag * .75, 2.2, 8);
      const d = r * (p.nom === 'Soleil' ? 7 : 6); ctx.drawImage(HALOS_P[p.nom], q[0] - d / 2, q[1] - d / 2, d, d);
    }
    visibles.push([q[0], q[1], p, r + 8]);
    if (calques.etoiles) etiquette(p.nom, q[0] + r + 7, q[1] + 5, { police: '700 15px "Alegreya Sans",sans-serif', couleur: COUL[p.nom] });
  }
  if (calques.messier) for (const o of messier) {
    if (o.mag > (vue.fov > 70 ? 5 : vue.fov > 40 ? 7 : 12)) continue;
    const h = local(o), q = projeter(h);
    if (!dedans(q) || cache(h)) continue;
    ctx.strokeStyle = '#8fd6bf'; ctx.lineWidth = 1.2; ctx.beginPath();
    if (o.type === 'Galaxie') ctx.ellipse(q[0], q[1], 7, 3.5, -.5, 0, 7);
    else if (o.type === 'Nébuleuse') ctx.rect(q[0] - 5, q[1] - 5, 10, 10);
    else ctx.arc(q[0], q[1], 5.5, 0, 7);
    ctx.stroke();
    visibles.push([q[0], q[1], o, 5]);
    if (calques.etoiles) etiquette(vue.fov < 40 ? o.nom : o.code, q[0] + 10, q[1] + 5, { couleur: '#8fd6bf' });
  }
  if (calques.etoiles) for (const [e, x, y, r] of noms) etiquette(e.nom, x + r * 2 + 5, y + 5);
  if (calques.noms) for (const c of constellations) {
    if (c.rang > (vue.fov > 100 ? 1 : vue.fov > 65 ? 2 : 3)) continue;
    const h = local(c), q = projeter(h);
    if (!dedans(q) || cache(h)) continue;
    etiquette(c.nom, q[0], q[1], { police: 'italic 500 17px Alegreya,Georgia,serif', couleur: '#8fb3bd', centre: true });
    visibles.push([q[0], q[1] - 5, c, 14]);
  }
  ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'].forEach((n, i) => {
    const q = projeter(A.direction(i * 45, -1.2));
    if (dedans(q)) etiquette(n, q[0], q[1] + 18, { police: `700 ${i % 2 ? 15 : 21}px "Alegreya Sans",sans-serif`, couleur: i % 2 ? '#b9c9c7' : '#fff', centre: true, force: true });
  });
  if (choix) dessinerChoix();
}
function dessinerChoix() {
  const h = local(choix), q = projeter(h);
  ctx.strokeStyle = '#ff8a73'; ctx.fillStyle = '#ff8a73'; ctx.lineWidth = 2;
  if (q && q[0] > 0 && q[0] < L && q[1] > 0 && q[1] < H) {
    if (choix.genre !== 'constellation') { ctx.beginPath(); ctx.arc(q[0], q[1], choix.genre === 'corps' ? 24 : 16, 0, 7); ctx.stroke(); }
    return;
  }
  // Hors champ : flèche qui indique où tourner
  const a = Math.atan2(-A.dot(axes.haut, h), A.dot(axes.droite, h)), r = Math.min(L, H) * .3;
  ctx.save(); ctx.translate(L / 2, H / 2); ctx.rotate(a); ctx.beginPath();
  ctx.moveTo(r + 26, 0); ctx.lineTo(r, -13); ctx.lineTo(r + 7, 0); ctx.lineTo(r, 13); ctx.closePath(); ctx.fill(); ctx.restore();
  const ecart = Math.round(Math.acos(borne(A.dot(axes.avant, h), -1, 1)) / RAD);
  etiquette(`${choix.nom || nomEtoile(choix)}, à ${ecart}°`, L / 2 + Math.cos(a) * (r - 34), H / 2 + Math.sin(a) * (r - 24), { centre: true, force: true, couleur: '#ffb3a4', police: '700 16px "Alegreya Sans",sans-serif' });
}

// ── Fiche d'un astre ────────────────────────────────────────────────────────
const nomEtoile = e => e.nom || (e.des ? `${e.des} ${nomConst[e.con] || e.con}` : 'Étoile');
const nombre = (x, n = 1) => x.toLocaleString('fr-FR', { minimumFractionDigits: n, maximumFractionDigits: n });
const POINTS = ['nord', 'nord-est', 'est', 'sud-est', 'sud', 'sud-ouest', 'ouest', 'nord-ouest'];
const heure = ms => {
  const d = new Date(ms), t = d.toLocaleTimeString('fr-FR', { hour: '2-digit', minute: '2-digit' });
  return d.toDateString() === new Date(instant).toDateString() ? t : 'demain ' + t;
};
function leverCoucher(o) {
  const h0 = o.nom === 'Soleil' || o.nom === 'Lune' ? -.833 : -.567, pas = 600000, r = {};
  const alt = ms => {
    const c = o.genre === 'corps' ? A.corps(ms)[o.nom] : o;
    return A.altAz(A.local(A.versHorizon(ms, lieu.lat, lieu.lon), c.v, c.km)).alt - h0;
  };
  let a = alt(instant); r.leve = a > 0;
  for (let i = 1; i <= 149 && !(r.lever && r.coucher); i++) {
    const t = instant + i * pas, b = alt(t);
    if (a <= 0 && b > 0) r.lever ??= t - pas * b / (b - a);
    if (a > 0 && b <= 0) r.coucher ??= t - pas * b / (b - a);
    a = b;
  }
  return r;
}
let evenements = null, evCle = '';
function majFiche() {
  $('fiche').hidden = !choix;
  if (!choix) return;
  const o = choix, p = A.altAz(local(o)), infos = [];
  $('f-nom').textContent = o.genre === 'etoile' ? nomEtoile(o) : o.nom;
  $('f-type').textContent =
    o.genre === 'etoile' ? (o.con ? `Étoile, constellation : ${nomConst[o.con] || o.con}` : 'Étoile')
    : o.genre === 'constellation' ? 'Constellation'
    : o.genre === 'messier' ? (o.nom === o.code ? '' : o.code + ', ') + (TYPES[o.type] || o.type).toLowerCase()
    : o.nom === 'Lune' ? `Éclairée à ${Math.round(o.phase * 100)} %` : o.nom === 'Soleil' ? 'Notre étoile' : 'Planète';
  infos.push(['Hauteur', p.alt < 0 ? `${nombre(p.alt)}° (sous l'horizon)` : nombre(p.alt) + '°']);
  infos.push(['Direction', `${POINTS[Math.round(p.az / 45) % 8]}, ${Math.round(p.az) % 360}°`]);
  const court = capteur.actif && L < 640; // en suivi, la fiche ne doit pas couvrir le centre du ciel
  if (!court && o.mag !== undefined && o.nom !== 'Soleil') infos.push(['Magnitude', nombre(o.mag)]);
  if (!court && o.km) infos.push(['Distance', `${(Math.round(o.km / 100) * 100).toLocaleString('fr-FR')} km`]);
  if (!court && o.ua) infos.push(['Distance', `${nombre(o.ua * 149.598, 0)} millions de km`]);
  if (o.genre !== 'constellation') {
    const cle = [o.nom, o.code, o.v, lieu.lat, lieu.lon, Math.round(instant / 600000)].join();
    if (cle !== evCle && !defile) { evCle = cle; evenements = leverCoucher(o); }
    const e = evenements;
    if (e && !defile) {
      if (!e.lever && !e.coucher) infos.push(['Visibilité', e.leve ? 'ne se couche pas' : 'ne se lève pas ici']);
      else for (const [n, t] of [['Lever', e.lever], ['Coucher', e.coucher]].filter(x => x[1]).sort((a, b) => a[1] - b[1])) infos.push([n, heure(t)]);
    }
  }
  $('f-infos').replaceChildren(...infos.flatMap(([a, b]) => {
    const t = document.createElement('dt'), d = document.createElement('dd'); t.textContent = a; d.textContent = b; return [t, d];
  }));
  $('f-centrer').hidden = capteur.actif;
}
function choisir(o, centrer) {
  choix = o; evCle = ''; majFiche(); sale = true;
  if (!o || !centrer) return;
  const p = A.altAz(local(o));
  if (p.alt < 0 && calques.sol) avis(`${$('f-nom').textContent} est sous l'horizon à cette heure. Masquez le sol dans Affichage pour le voir.`);
  if (!capteur.actif) voler(p.az, borne(p.alt - (L < 640 ? vue.fov * .2 : 0), -89, 89)); // sur mobile, l'astre reste au-dessus de la fiche
}
function voler(az, alt) {
  const d = ((az - vue.az + 540) % 360) - 180;
  vol = { a0: vue.az, h0: vue.alt, da: d, dh: alt - vue.alt, t0: performance.now(), dur: sobre ? 1 : 800 }; sale = true;
}

// ── Avis ────────────────────────────────────────────────────────────────────
let minuterieAvis;
function avis(txt, duree = 6000) {
  clearTimeout(minuterieAvis);
  $('avis').textContent = txt || ''; $('avis').hidden = !txt;
  if (txt && duree) minuterieAvis = setTimeout(() => $('avis').hidden = true, duree);
}

// ── Souris, doigts, clavier ─────────────────────────────────────────────────
const doigts = new Map(); let pince = 0, chemin = 0;
const zoomer = k => { vue.fov = borne(vue.fov * k, 8, 150); sale = true; };
ciel.addEventListener('pointerdown', e => {
  ciel.setPointerCapture(e.pointerId); doigts.set(e.pointerId, [e.clientX, e.clientY]);
  if (doigts.size === 1) chemin = 0; else chemin = 99;
  pince = 0; vol = null; ciel.classList.add('prise'); fermerPanneaux();
});
ciel.addEventListener('pointermove', e => {
  const d = doigts.get(e.pointerId); if (!d) return;
  const dx = e.clientX - d[0], dy = e.clientY - d[1];
  doigts.set(e.pointerId, [e.clientX, e.clientY]);
  if (doigts.size >= 2) {
    const [a, b] = [...doigts.values()], n = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (pince && n) zoomer(pince / n);
    pince = n; return;
  }
  chemin += Math.abs(dx) + Math.abs(dy);
  if (chemin < 5) return;
  const degPx = 1 / ech / RAD;
  if (capteur.actif) {
    // En suivi, glisser recale la boussole sur le ciel réel
    capteur.recal -= dx * degPx / Math.max(.3, Math.cos(Math.asin(borne(axes.avant[2], -1, 1)))); capteur.calibre = true;
    if (capteur.brut) appliquerOrientation(true);
  } else {
    vue.az = A.mod360(vue.az - dx * degPx / Math.max(.15, A.cos(vue.alt)));
    vue.alt = borne(vue.alt + dy * degPx, -89, 89);
  }
  sale = true;
});
const lacher = e => {
  if (!doigts.delete(e.pointerId)) return;
  pince = 0; if (!doigts.size) ciel.classList.remove('prise');
  if (e.type === 'pointerup' && chemin < 5 && !doigts.size) {
    let mieux = null, dm = e.pointerType === 'mouse' ? 18 : 30;
    for (const [x, y, o, r] of visibles) {
      const d = Math.hypot(x - e.clientX, y - e.clientY) - Math.min(r, 14) * 1.5; // les astres brillants attirent davantage
      if (d < dm) { dm = d; mieux = o; }
    }
    choisir(mieux);
  }
};
ciel.addEventListener('pointerup', lacher); ciel.addEventListener('pointercancel', lacher);
ciel.addEventListener('wheel', e => { e.preventDefault(); zoomer(Math.exp(borne(e.deltaY * (e.deltaMode ? 30 : 1), -120, 120) * .0016)); }, { passive: false });
ciel.addEventListener('keydown', e => {
  const p = vue.fov / 15, t = { ArrowLeft: [-p, 0], ArrowRight: [p, 0], ArrowUp: [0, p], ArrowDown: [0, -p] }[e.key];
  if (t) { vol = null; vue.az = A.mod360(vue.az + t[0]); vue.alt = borne(vue.alt + t[1], -89, 89); sale = true; e.preventDefault(); }
  else if (e.key === '+' || e.key === '=') zoomer(.85);
  else if (e.key === '-') zoomer(1.18);
  else if (e.key === 'Escape') choisir(null);
});

// ── Capteurs du téléphone ───────────────────────────────────────────────────
const angleEcran = () => screen.orientation?.angle ?? window.orientation ?? 0;
function surOrientation(e) {
  if (e.alpha === null || e.beta === null) return;
  const abs = e.type === 'deviceorientationabsolute' || e.absolute === true;
  if (capteur.absolu && !abs) return; // Android : on préfère le flux calé sur le nord
  capteur.absolu ||= abs;
  capteur.dernier = performance.now();
  capteur.brut = { a: e.alpha, b: e.beta, g: e.gamma, cap: e.webkitCompassHeading, abs };
  appliquerOrientation(false);
}
function appliquerOrientation(net) {
  const { a, b, g, cap, abs } = capteur.brut, q = A.axesTelephone(a, b, g, angleEcran());
  const decl = A.declinaison(DONNEES.declinaison, lieu.lat, lieu.lon);
  let ecart = 0;
  if (abs) { ecart = decl; capteur.calibre = true; }
  else if (typeof cap === 'number' && cap >= 0) {
    // iPhone : alpha part d'une origine arbitraire, la boussole donne le nord quand le téléphone est assez à plat
    if (q.fiable && !net) {
      const vu = ((cap + decl - q.cap) % 360 + 540) % 360 - 180;
      if (capteur.boussole === null) capteur.boussole = vu;
      else capteur.boussole += (((vu - capteur.boussole) % 360 + 540) % 360 - 180) * .05;
      capteur.calibre = true;
    }
    ecart = capteur.boussole ?? 0;
  }
  ecart += capteur.recal;
  const cible = { droite: A.pivoter(q.droite, ecart), haut: A.pivoter(q.haut, ecart), avant: A.pivoter(q.avant, ecart) };
  const c = capteur.axes;
  if (!c || net) capteur.axes = cible;
  else {
    // Lissage : fort à l'arrêt (tremblements), faible pendant un vrai mouvement
    const d = Math.acos(borne(Math.min(A.dot(c.avant, cible.avant), A.dot(c.haut, cible.haut)), -1, 1)) / RAD;
    const k = borne(.08 + d * .09, .08, .85), mix = n => c[n].map((x, i) => x + (cible[n][i] - x) * k);
    const avant = A.unit(mix('avant')), h = mix('haut'), p = A.dot(h, avant), haut = A.unit(h.map((x, i) => x - p * avant[i]));
    capteur.axes = { avant, haut, droite: [avant[1] * haut[2] - avant[2] * haut[1], avant[2] * haut[0] - avant[0] * haut[2], avant[0] * haut[1] - avant[1] * haut[0]] };
  }
  if (!capteur.guide && performance.now() - capteur.debut > 900) { capteur.guide = 1; guider(); }
  if (capteur.guide === 1 && capteur.calibre) { capteur.guide = 2; guider(); }
  sale = true;
}
function guider() {
  const b = capteur.brut, boussole = b.abs || (typeof b.cap === 'number' && b.cap >= 0);
  if (capteur.calibre) avis('Pointez le téléphone vers le ciel. Si le ciel est décalé, faites-le glisser du doigt pour le recaler.', 8000);
  else if (boussole) avis('Tenez le téléphone à plat un instant pour trouver le nord.', 0);
  else { capteur.guide = 2; avis('Pas de boussole ici : visez un astre connu, puis faites glisser le ciel du doigt pour l\'aligner.', 10000); }
}
const EVTS = ['deviceorientationabsolute', 'deviceorientation'];
let permissions = null; // seulement quand la page est publiée comme artefact Claude
if (tactile && window.claude?.use) window.claude.use('permissions').then(p => permissions = p).catch(() => {});
async function demarrerSuivi() {
  try {
    const D = window.DeviceOrientationEvent;
    if (permissions) {
      const etat = await permissions.state('motion');
      if (etat === 'unavailable') throw 0;
      if (etat !== 'granted') await permissions.request(['motion']); // recharge la page si accepté
    }
    if (D.requestPermission) {
      const r = await D.requestPermission();
      if (r !== 'granted') { avis('Accès aux capteurs refusé. Autorisez « Mouvement et orientation » pour ce site, puis réessayez.', 9000); return; }
    }
  } catch { avis('Les capteurs de mouvement sont bloqués ici. Ouvrez la page dans Safari ou Chrome, en https.', 9000); return; }
  Object.assign(capteur, { actif: true, axes: null, brut: null, recal: 0, boussole: null, absolu: false, calibre: false, guide: 0, dernier: 0, debut: performance.now() });
  EVTS.forEach(n => addEventListener(n, surOrientation));
  vol = null; vue.fov = Math.min(vue.fov, 65);
  $('suivre').setAttribute('aria-pressed', 'true'); $('suivre').textContent = 'Arrêter le suivi';
  try { capteur.veille = await navigator.wakeLock?.request('screen'); } catch { /* facultatif */ }
  setTimeout(() => {
    if (capteur.actif && !capteur.dernier) { arreterSuivi(); avis('Aucun capteur de mouvement ne répond ici. Ouvrez la page dans Safari ou Chrome, ou faites glisser le ciel du doigt.', 9000); }
  }, 2000);
  majFiche();
}
function arreterSuivi() {
  EVTS.forEach(n => removeEventListener(n, surOrientation));
  if (capteur.axes) { const p = A.altAz(capteur.axes.avant); vue.az = p.az; vue.alt = borne(p.alt, -89, 89); }
  capteur.actif = false; capteur.veille?.release?.().catch(() => {}); capteur.veille = null;
  $('suivre').setAttribute('aria-pressed', 'false'); $('suivre').textContent = 'Suivre le téléphone';
  avis(''); majFiche(); sale = true;
}
$('suivre').onclick = () => capteur.actif ? arreterSuivi() : demarrerSuivi();

// ── Lieu ────────────────────────────────────────────────────────────────────
const coordTexte = (a, o) => `${nombre(Math.abs(a), 2)}° ${a < 0 ? 'S' : 'N'}, ${nombre(Math.abs(o), 2)}° ${o < 0 ? 'O' : 'E'}`;
function majLieu(l) {
  lieu = l; ecrire('lieu', l); afficherLieu(); calculerCiel(); majFiche();
  $('accueil').hidden = true;
}
function afficherLieu() { $('lieu').textContent = lieu.nom; $('lat').value = lieu.lat.toFixed(3); $('lon').value = lieu.lon.toFixed(3); }
function localiser() {
  const echec = refus => {
    $('accueil').hidden = true; ouvrir('p-lieu');
    avis(refus ? 'Position non autorisée ici. Choisissez une ville ou entrez vos coordonnées.' : 'Position introuvable. Choisissez une ville ou entrez vos coordonnées.', 8000);
  };
  if (!navigator.geolocation) return echec(false);
  avis('Recherche de votre position…', 0);
  navigator.geolocation.getCurrentPosition(p => {
    const { latitude: a, longitude: o } = p.coords;
    fermerPanneaux(); majLieu({ nom: 'Ma position', lat: a, lon: o }); if (!capteur.actif) avis(`Ciel calé sur votre position : ${coordTexte(a, o)}.`);
  }, e => echec(e.code === 1), { timeout: 15000, maximumAge: 600000 });
}
$('gps').onclick = localiser;
$('a-go').onclick = () => { $('accueil').hidden = true; if (tactile) demarrerSuivi(); localiser(); };
$('a-ville').onclick = () => { $('accueil').hidden = true; ouvrir('p-lieu'); };
$('a-paris').onclick = () => majLieu(VILLES[0]);
const simple = s => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
function remplir(id, lignes) {
  $(id).replaceChildren(...lignes.map(([a, b, f]) => {
    const n = document.createElement('button'), s = document.createElement('span');
    n.type = 'button'; n.textContent = a; s.textContent = b; n.append(s); n.onclick = f; return n;
  }));
  if (!lignes.length) { const p = document.createElement('p'); p.className = 'doux'; p.textContent = 'Aucun résultat.'; $(id).append(p); }
}
const majVilles = () => remplir('villes', VILLES.filter(v => simple(v.nom).includes(simple($('ville').value.trim()))).map(v => [v.nom, '', () => { fermerPanneaux(); avis(''); majLieu(v); }]));
$('ville').oninput = majVilles;
$('coord').onsubmit = e => {
  e.preventDefault();
  const lit = id => { const s = $(id).value.trim().replace(',', '.'); return s === '' ? NaN : +s; }, a = lit('lat'), o = lit('lon');
  if (!(Math.abs(a) <= 90 && Math.abs(o) <= 180)) return avis('Latitude entre −90 et 90, longitude entre −180 et 180.');
  fermerPanneaux(); majLieu({ nom: coordTexte(a, o), lat: a, lon: o });
};

// ── Recherche et affichage ──────────────────────────────────────────────────
const index = [...planetes.map(o => [o.nom, o.nom === 'Soleil' ? 'étoile' : o.nom === 'Lune' ? 'satellite' : 'planète', o]),
  ...constellations.filter((c, i, t) => t.findIndex(d => d.id === c.id) === i).map(o => [o.nom, 'constellation', o]),
  ...messier.map(o => [o.nom === o.code ? o.code : `${o.nom} (${o.code})`, (TYPES[o.type] || o.type).toLowerCase(), o]),
  ...etoiles.filter(e => e.nom).map(o => [o.nom, nomConst[o.con] || 'étoile', o])].map(l => [...l, simple(l[0])]);
function majRecherche() {
  const q = simple($('q').value.trim());
  const l = q ? index.filter(x => x[3].includes(q)).sort((a, b) => b[3].startsWith(q) - a[3].startsWith(q)).slice(0, 30) : index.slice(0, 9);
  remplir('resultats', l.map(([n, t, o]) => [n, t, () => { fermerPanneaux(); choisir(o, true); }]));
}
$('q').oninput = majRecherche;
$('q').onkeydown = e => { if (e.key === 'Enter') $('resultats').querySelector('button')?.click(); };
for (const [k, t] of Object.entries({ lignes: 'Tracé des constellations', noms: 'Noms des constellations', etoiles: 'Noms des étoiles et planètes', voie: 'Voie lactée', messier: 'Objets Messier', grille: 'Grille de hauteur et d\'azimut', sol: 'Sol et horizon', jour: 'Lumière du jour', rouge: 'Vision de nuit (rouge)' })) {
  const l = document.createElement('label'), i = document.createElement('input');
  i.type = 'checkbox'; i.id = 'c-' + k; i.checked = calques[k]; l.append(i, t); $('calques').append(l);
  i.onchange = () => { calques[k] = i.checked; ecrire('calques', calques); $('rouge').hidden = !calques.rouge; sale = true; };
}
$('rouge').hidden = !calques.rouge;
function fermerPanneaux() { document.querySelectorAll('.panneau').forEach(p => p.hidden = true); document.querySelectorAll('[data-panneau]').forEach(b => b.setAttribute('aria-expanded', 'false')); }
function ouvrir(id) {
  const cacher = !$(id).hidden; fermerPanneaux(); if (cacher) return;
  $(id).hidden = false; document.querySelector(`[data-panneau=${id}]`).setAttribute('aria-expanded', 'true');
  if (id === 'p-recherche') { $('q').value = ''; majRecherche(); $('q').focus(); }
  if (id === 'p-lieu') { $('ville').value = ''; majVilles(); }
}
document.querySelectorAll('[data-panneau]').forEach(b => b.onclick = () => ouvrir(b.dataset.panneau));
addEventListener('keydown', e => { if (e.key === 'Escape') fermerPanneaux(); });
$('f-fermer').onclick = () => choisir(null);
$('f-centrer').onclick = () => choisir(choix, true);

// ── Temps ───────────────────────────────────────────────────────────────────
function majDate() {
  if (document.activeElement === $('date') && !defile) return;
  const d = new Date(instant); $('date').value = new Date(instant - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
}
function allerA(ms, enDirect = false) {
  instant = ms; direct = enDirect; $('direct').setAttribute('aria-pressed', enDirect);
  calculerCiel(); majDate(); majFiche();
}
function defiler(v) { defile = v; $('defiler').setAttribute('aria-pressed', v); if (v) { direct = false; $('direct').setAttribute('aria-pressed', 'false'); } else majFiche(); }
document.querySelectorAll('[data-h]').forEach(b => b.onclick = () => allerA(instant + b.dataset.h * 3600000));
$('date').onchange = () => { const t = new Date($('date').value).getTime(); if (!isNaN(t)) { defiler(false); allerA(t); } };
$('defiler').onclick = () => defiler(!defile);
$('direct').onclick = () => { defiler(false); $('date').blur(); allerA(Date.now(), true); };
$('soir').onclick = () => {
  // Première nuit noire (Soleil sous −12°) à venir ; en été aux hautes latitudes, le plus sombre
  defiler(false);
  let t = Date.now(), mieux = t, bas = 99;
  const alt = ms => A.altAz(A.local(A.versHorizon(ms, lieu.lat, lieu.lon), A.corps(ms).Soleil.v)).alt;
  if (alt(t) < -12) { allerA(t, true); return avis('Il fait déjà nuit : ciel en direct.'); }
  for (let i = 0; i < 288; i++) { const x = t + i * 300000, a = alt(x); if (a < bas) { bas = a; mieux = x; } if (a < -12) break; }
  allerA(mieux); avis(`Ciel de ${new Date(mieux).toLocaleString('fr-FR', { weekday: 'long', hour: '2-digit', minute: '2-digit' })} (heure de votre appareil).`);
};

// ── Boucle ──────────────────────────────────────────────────────────────────
function taille() {
  L = innerWidth; H = innerHeight; dpr = Math.min(devicePixelRatio || 1, 2);
  ciel.width = L * dpr; ciel.height = H * dpr;
  const f = Math.min(dpr, 1.5); fond.width = L * f; fond.height = H * f; // le fond, flou, se contente de moins
  sale = true;
}
addEventListener('resize', taille);
let precedent = performance.now(), derniereFiche = 0;
function image(t) {
  const dt = Math.min(100, t - precedent); precedent = t;
  if (defile) { instant += dt * 1200; calculerCiel(); if (t - derniereFiche > 250) { derniereFiche = t; majDate(); majFiche(); } } // 20 min par seconde
  if (vol) {
    const x = Math.min(1, (t - vol.t0) / vol.dur), k = x < 0 ? 0 : x * x * (3 - 2 * x);
    vue.az = A.mod360(vol.a0 + vol.da * k); vue.alt = vol.h0 + vol.dh * k; sale = true; if (x >= 1) vol = null;
  }
  if (sale) { sale = false; dessiner(); }
  requestAnimationFrame(image);
}
setInterval(() => { if (direct && !document.hidden) { instant = Date.now(); calculerCiel(); majDate(); if (choix) majFiche(); } }, 1000);
document.addEventListener('visibilitychange', async () => {
  if (!document.hidden && capteur.actif) try { capteur.veille = await navigator.wakeLock?.request('screen'); } catch { /* facultatif */ }
});
fond.addEventListener('webglcontextlost', e => { e.preventDefault(); u = null; });
fond.addEventListener('webglcontextrestored', () => { preparerFond(); sale = true; });

$('suivre').hidden = !tactile;
if (tactile) {
  $('a-texte').textContent = 'Partagez votre position, puis pointez votre téléphone vers le ciel : la carte suit vos mouvements et nomme ce que vous regardez.';
  $('a-go').textContent = 'Commencer';
}
$('accueil').hidden = lieuConnu;
if (lieu.lat < 0) vue.az = 0; // hémisphère sud : le ciel actif est au nord
afficherLieu(); preparerFond(); taille(); allerA(Date.now(), true);
document.fonts?.ready.then(() => sale = true);
if (lieuConnu && A.altAz(planetes[0].h).alt > 0 && !calques.jour) avis('Il fait jour : les étoiles sont affichées comme s\'il faisait nuit.');
requestAnimationFrame(image);
}
