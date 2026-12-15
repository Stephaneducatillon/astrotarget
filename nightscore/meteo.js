  // src/meteo.js — prévision horaire Open-Meteo
  //
  // Une seule requête par lieu ramène 9 jours d'heures (la veille et les huit
  // suivants) : nuages par étage, humidité, rosée, vent au sol et vent à
  // 250 hPa. Tout le reste — score à l'heure choisie, rangées de la bande de
  // nuit, palmarès des nuits — s'en déduit localement, sans autre appel.
  // La dernière prévision reçue est gardée dans le navigateur : hors ligne,
  // l'application s'en sert en le signalant.
  var majRailMeteo = () => {};
  var majChampsQuand = () => {};
  var choisirLieu = () => {};
  var chargeJeton = 0;
  var cacheNuits = { cle: null, nuits: [] };
  var OPEN_METEO = {
    cloud_cover: "nuages",
    cloud_cover_low: "bas",
    cloud_cover_mid: "moyen",
    cloud_cover_high: "haut",
    relative_humidity_2m: "humidite",
    dew_point_2m: "rosee",
    temperature_2m: "temp",
    wind_speed_10m: "vent",
    wind_gusts_10m: "rafales",
    wind_speed_250hPa: "jet",
    precipitation_probability: "pluie",
    visibility: "visi"
  };
  var CHAMPS_METEO = Object.values(OPEN_METEO);
  var FRAICHEUR_MIN = 45;
  function cleMeteo(lat, lng) {
    return `nightscore-meteo-${lat.toFixed(2)},${lng.toFixed(2)}`;
  }
  function decodePrevision(brut, perime = false) {
    const temps = brut?.hourly?.time;
    if (!Array.isArray(temps) || !temps.length) throw new Error("réponse vide");
    const heures = temps.map((s, i) => {
      const h = { t: s * 1e3 };
      for (const [api, nom] of Object.entries(OPEN_METEO)) {
        const v = brut.hourly[api]?.[i];
        h[nom] = v === null || v === void 0 ? null : Number(v);
      }
      return h;
    }).filter((h) => h.nuages !== null);
    if (!heures.length) throw new Error("prévision vide");
    return { recu: new Date(brut.recu), perime, heures };
  }
  async function chargePrevision(force = false) {
    const { lat, lng } = etat.lieu;
    const cle = cleMeteo(lat, lng);
    const jeton = ++chargeJeton;
    let cache = null;
    try {
      cache = JSON.parse(localStorage.getItem(cle) || "null");
    } catch {
    }
    let enCache = null;
    try {
      enCache = cache ? decodePrevision(cache) : null;
    } catch {
    }
    if (enCache && !force && Date.now() - cache.recu < FRAICHEUR_MIN * 6e4) {
      etat.prevision = enCache;
      etat.previsionEtat = "ok";
      calculer();
      return;
    }
    etat.prevision = enCache;
    etat.previsionEtat = "charge";
    majRailMeteo();
    const url = "https://api.open-meteo.com/v1/forecast" + `?latitude=${lat.toFixed(4)}&longitude=${lng.toFixed(4)}` + `&hourly=${Object.keys(OPEN_METEO).join(",")}` + "&past_days=1&forecast_days=8&timeformat=unixtime&timezone=UTC&wind_speed_unit=kmh";
    const ctrl = new AbortController();
    const minuteur = setTimeout(() => ctrl.abort(), 15e3);
    try {
      let rep;
      try {
        rep = await fetch(url, { signal: ctrl.signal });
      } catch (e) {
        throw new Error(e.name === "AbortError" ? "délai dépassé" : "pas de réseau");
      }
      if (!rep.ok) throw new Error(`réponse ${rep.status}`);
      const brut = await rep.json();
      brut.recu = Date.now();
      const p = decodePrevision(brut);
      if (jeton !== chargeJeton) return;
      try {
        localStorage.setItem(cle, JSON.stringify({ recu: brut.recu, hourly: brut.hourly }));
      } catch {
      }
      etat.prevision = p;
      etat.previsionEtat = "ok";
    } catch (e) {
      if (jeton !== chargeJeton) return;
      etat.previsionEtat = "erreur";
      etat.previsionMsg = e.message;
      if (enCache) etat.prevision = { ...enCache, perime: true };
    } finally {
      clearTimeout(minuteur);
    }
    calculer();
  }
  // Valeurs interpolées entre les deux heures qui encadrent l'instant.
  function meteoA(date) {
    const p = etat.prevision;
    if (!p || !date) return null;
    const H = p.heures;
    const t = date.getTime();
    if (t < H[0].t || t > H[H.length - 1].t) return null;
    let i = clip(Math.floor((t - H[0].t) / 36e5), 0, H.length - 1);
    while (i > 0 && H[i].t > t) i--;
    while (i < H.length - 1 && H[i + 1].t <= t) i++;
    const a = H[i], b = H[i + 1] ?? a;
    if (b.t - a.t > 3 * 36e5) return null;
    const f = b.t === a.t ? 0 : (t - a.t) / (b.t - a.t);
    const out = { t };
    for (const k of CHAMPS_METEO) {
      const va = a[k], vb = b[k];
      out[k] = va === null ? vb : vb === null ? va : va + (vb - va) * f;
    }
    return out;
  }
  // Couverture « effective » : les nuages, plus la brume que l'humidité
  // et une visibilité réduite ajoutent au voile.
  function nuagesEffectifs(h) {
    let n = h.nuages ?? 0;
    if (h.humidite !== null && h.humidite > 85) n += (h.humidite - 85) * 1.5;
    if (h.visi !== null && h.visi < 1e4) n += (1e4 - h.visi) / 1e4 * 30;
    return clip(n, 0, 100);
  }
  // Turbulence de 1 (très stable) à 5 (très agité). Le courant-jet domine :
  // sous 40 km/h à 250 hPa l'image est calme, au-delà de 150 km/h elle bout.
  // Le vent au sol et ses rafales secouent l'instrument et la couche limite.
  function estimeSeeing(h) {
    const pv = clip(((h.vent ?? 10) - 8) / 25, 0, 1);
    const pr = clip(((h.rafales ?? 20) - 20) / 40, 0, 1);
    let idx;
    if (h.jet === null || h.jet === void 0) {
      idx = 0.35 + 0.45 * pv + 0.2 * pr;
    } else {
      const pj = clip((h.jet - 40) / 110, 0, 1);
      idx = 0.65 * pj + 0.2 * pv + 0.15 * pr;
    }
    return clip(1 + Math.round(idx * 4), 1, 5);
  }
  function alertesPour(h) {
    const out = [];
    const ecart = h.temp !== null && h.rosee !== null ? h.temp - h.rosee : null;
    if (ecart !== null && ecart <= 2) out.push(["Buée quasi certaine : température au point de rosée. Résistance chauffante indispensable.", "stop"]);
    else if (ecart !== null && ecart <= 4) out.push([`Risque de buée : ${ecart.toFixed(1)} °C seulement au-dessus du point de rosée.`, "alerte"]);
    if (h.pluie !== null && h.pluie >= 50) out.push([`Pluie probable (${Math.round(h.pluie)} %) : gardez le matériel à l’abri.`, "stop"]);
    else if (h.pluie !== null && h.pluie >= 25) out.push([`Averses possibles (${Math.round(h.pluie)} %).`, "alerte"]);
    if (h.rafales !== null && h.rafales >= 40) out.push([`Rafales à ${Math.round(h.rafales)} km/h : un tube long ou un smart telescope va bouger.`, "alerte"]);
    if (h.haut !== null && h.haut >= 40 && (h.bas ?? 0) < 20 && (h.moyen ?? 0) < 20) out.push(["Voile de cirrus : le ciel paraît dégagé mais les objets faibles s’éteignent.", "alerte"]);
    if (h.temp !== null && h.temp <= 0) out.push([`Gel (${Math.round(h.temp)} °C) : batteries et doigts souffrent.`, "info"]);
    return out;
  }
  function appliquePrevision() {
    if (!etat.meteoAuto) return;
    const h = meteoA(etat.date);
    if (!h) return;
    etat.nuages = Math.round(nuagesEffectifs(h));
    etat.seeing = estimeSeeing(h);
  }
  function choisirHeure(date) {
    etat.date = date;
    majChampsQuand();
    calculer();
  }
  function couleurSeeing(s) {
    return ["", "var(--score-90)", "var(--score-75)", "var(--score-60)", "var(--score-45)", "var(--score-00)"][s];
  }
  // Deux rangées calées sur la bande crépusculaire : nuages heure par heure
  // (sombre = dégagé, clair = couvert) et turbulence estimée.
  function rangeesMeteo(t0, t1) {
    const span = t1 - t0;
    const bloc = el("div", { class: "meteo-bande" });
    if (!etat.prevision) {
      bloc.append(el("div", {
        class: "meteo-vide",
        text: etat.previsionEtat === "charge" ? "Chargement de la prévision météo…" : etat.previsionEtat === "erreur" ? `Prévision météo indisponible : ${etat.previsionMsg}.` : "Prévision météo en attente."
      }));
      return bloc;
    }
    const rangNuages = el("div", { class: "rang rang-nuages" });
    const rangSeeing = el("div", { class: "rang rang-seeing" });
    const rangHeures = el("div", { class: "rang-heures" });
    const debut = new Date(t0);
    debut.setMinutes(0, 0, 0);
    let couvertes = 0, total = 0;
    for (let t = debut.getTime(); t < t1; t += 36e5) {
      const g = Math.max(t, t0), d = Math.min(t + 36e5, t1);
      if (d <= g) continue;
      total++;
      const left = (g - t0) / span * 100, width = (d - g) / span * 100;
      const pos = `left:${left}%;width:${width}%`;
      const heure = new Date(t).getHours();
      const cible = new Date(Math.min(Math.max(t, t0 + 6e4), t1 - 6e4));
      const h = meteoA(new Date((g + d) / 2));
      if (width > 2.2) {
        if (t >= t0) rangHeures.append(el("span", { style: `left:${left}%`, text: `${heure}h` }));
      }
      if (!h) {
        rangNuages.append(el("button", { type: "button", class: "c hors", style: pos, title: `${heure} h — hors prévision`, onclick: () => choisirHeure(cible) }));
        rangSeeing.append(el("span", { class: "c hors", style: pos }));
        continue;
      }
      couvertes++;
      const n = nuagesEffectifs(h);
      const s = estimeSeeing(h);
      const titre = `${heure} h — nuages ${Math.round(h.nuages)} % (bas ${Math.round(h.bas ?? 0)}, moyens ${Math.round(h.moyen ?? 0)}, hauts ${Math.round(h.haut ?? 0)}), turbulence ${["", "très stable", "bonne", "moyenne", "agitée", "très agitée"][s]}, vent ${Math.round(h.vent ?? 0)} km/h, humidité ${Math.round(h.humidite ?? 0)} %`;
      rangNuages.append(el("button", {
        type: "button",
        class: "c",
        style: `${pos};background:color-mix(in srgb, var(--clair) ${Math.round(n * 0.72)}%, var(--crep-noir))`,
        title: titre,
        "aria-label": titre,
        onclick: () => choisirHeure(cible)
      }, width > 3.2 ? [el("span", { style: n > 45 ? "color:var(--creux)" : "", text: `${Math.round(n)}` })] : []));
      rangSeeing.append(el("span", { class: "c", style: `${pos};background:${couleurSeeing(s)}`, title: titre }));
    }
    bloc.append(rangNuages, rangSeeing, rangHeures);
    bloc.append(el("div", { class: "meteo-legende" }, [
      el("span", {}, [el("i", { class: "pastille-nuage" }), "nuages en % (sombre = dégagé)"]),
      el("span", {}, [el("i", { class: "pastille-seeing" }), "turbulence (clair = stable, orangé = agité)"]),
      couvertes < total ? el("span", { class: "hors-note", text: "zones hachurées : hors prévision" }) : null
    ]));
    return bloc;
  }
  // ── Les nuits à venir ─────────────────────────────────────────────────
  function nuitDe(date) {
    const j = new Date(date.getFullYear(), date.getMonth(), date.getDate(), 12);
    if (date.getHours() < 12) j.setDate(j.getDate() - 1);
    return j;
  }
  function calculeNuits() {
    const { lat, lng } = etat.lieu;
    const premier = nuitDe(/* @__PURE__ */ new Date());
    const nuits = [];
    for (let k = 0; k < 8; k++) {
      const jour = new Date(premier.getFullYear(), premier.getMonth(), premier.getDate() + k, 12);
      const c = crepuscules(jour, lat, lng);
      const de = c.astroFin ?? c.nautiqueFin, a = c.astroDebut ?? c.nautiqueDebut;
      const noire = !!(c.astroFin && c.astroDebut);
      if (!de || !a || a <= de) continue;
      const ech = [];
      for (let t = de.getTime(); t <= a.getTime(); t += 30 * 6e4) {
        const d = new Date(t);
        const h = meteoA(d);
        if (!h) continue;
        const ciel = etatDuCiel(d, lat, lng);
        ech.push({
          d,
          n: nuagesEffectifs(h),
          s: estimeSeeing(h),
          lune: moonEffective(ciel.lunePct, ciel.altLune),
          buee: h.temp !== null && h.rosee !== null && h.temp - h.rosee <= 2,
          pluie: h.pluie ?? 0
        });
      }
      if (ech.length < 2) continue;
      const moy = (f) => ech.reduce((s, e) => s + f(e), 0) / ech.length;
      const nuages = moy((e) => e.n), seeing = moy((e) => e.s), lune = moy((e) => e.lune);
      const clair = ech.filter((e) => e.n < 30).length * 0.5;
      const note = 100 * Math.pow(1 - nuages / 100, 1.3) * (1 - 0.45 * lune / 100) * (0.8 + 0.2 * (5 - seeing) / 4);
      let meilleur = ech[0], mScore = -1;
      for (const e of ech) {
        const sc = (100 - e.n) * (1 - 0.4 * e.lune / 100) - e.s * 3;
        if (sc > mScore) {
          mScore = sc;
          meilleur = e;
        }
      }
      const milieu = new Date((de.getTime() + a.getTime()) / 2);
      nuits.push({
        jour,
        de,
        a,
        noire,
        nuages,
        seeing,
        clair,
        lunePct: etatDuCiel(milieu, lat, lng).lunePct,
        buee: ech.some((e) => e.buee),
        pluie: Math.max(...ech.map((e) => e.pluie)),
        partielle: ech.length < (a - de) / (30 * 6e4),
        note: Math.round(note),
        meilleur: meilleur.d,
        ech
      });
    }
    return nuits;
  }
  function dessineNuits() {
    const hote = $("#liste-nuits");
    if (!hote) return;
    hote.textContent = "";
    if (!etat.prevision) {
      hote.append(el("p", { class: "nuits-vide", text: etat.previsionEtat === "erreur" ? `Prévision indisponible (${etat.previsionMsg}) : le palmarès des nuits reviendra avec le réseau.` : "Chargement de la prévision…" }));
      return;
    }
    const { lat, lng } = etat.lieu;
    const cle = `${lat},${lng},${etat.prevision.recu.getTime()},${nuitDe(/* @__PURE__ */ new Date()).getTime()}`;
    if (cacheNuits.cle !== cle) cacheNuits = { cle, nuits: calculeNuits() };
    const nuits = cacheNuits.nuits;
    if (!nuits.length) {
      hote.append(el("p", { class: "nuits-vide", text: "Pas de nuit exploitable dans la période de prévision à cette latitude." }));
      return;
    }
    const meilleure = Math.max(...nuits.map((n) => n.note));
    const choisie = nuitDe(etat.date).getTime();
    const rangee = el("div", { class: "nuits-rangee" });
    for (const n of nuits) {
      const jour = n.jour.toLocaleDateString("fr-FR", { weekday: "short", day: "numeric" });
      const teinte = teinteScore(n.note);
      const barre = el("div", { class: "mini-nuages" });
      const span = n.a - n.de;
      for (const e of n.ech) {
        barre.append(el("i", {
          style: `left:${(e.d - n.de) / span * 100}%;width:${30 * 6e4 / span * 100 + 0.5}%;background:color-mix(in srgb, var(--clair) ${Math.round(e.n * 0.72)}%, var(--crep-noir))`
        }));
      }
      const infos = [
        n.clair ? `${dureeTexte(n.clair * 60)} dégagées` : "aucune heure dégagée",
        `Lune ${Math.round(n.lunePct)} %`
      ];
      rangee.append(el("button", {
        type: "button",
        class: "nuit-carte",
        "data-choisie": n.jour.getTime() === choisie ? "oui" : "non",
        "data-meilleure": n.note === meilleure && n.note >= 40 ? "oui" : "non",
        title: `Nuit ${n.noire ? "astronomique" : "nautique"} de ${hhmm(n.de)} à ${hhmm(n.a)} — nuages moyens ${Math.round(n.nuages)} %. Cliquer pour se placer à la meilleure heure (${hhmm(n.meilleur)}).`,
        onclick: () => choisirHeure(new Date(n.meilleur))
      }, [
        el("span", { class: "nuit-jour", text: jour }),
        el("span", { class: "nuit-note", style: `--teinte:${teinte}` }, [String(n.note), el("small", { text: "/100" })]),
        barre,
        el("span", { class: "nuit-infos", text: infos.join(" · ") }),
        el("span", { class: "nuit-drapeaux" }, [
          n.pluie >= 50 ? el("em", { "data-ton": "stop", text: "pluie" }) : null,
          n.buee ? el("em", { "data-ton": "alerte", text: "buée" }) : null,
          !n.noire ? el("em", { text: "pas de nuit noire" }) : null,
          n.partielle ? el("em", { text: "prévision partielle" }) : null,
          n.clair > 0 ? el("span", { class: "nuit-meilleure", text: `idéal vers ${hhmm(n.meilleur)}` }) : null
        ])
      ]));
    }
    hote.append(rangee);
  }
  // ── Position de l'appareil → commune la plus proche (pour son Bortle) ─
  function boutonPosition() {
    const note = el("p", { class: "note-meteo" });
    const b = el("button", {
      type: "button",
      class: "bouton position",
      text: "Utiliser ma position",
      onclick: () => {
        if (!navigator.geolocation) {
          note.textContent = "Géolocalisation non disponible dans ce navigateur.";
          return;
        }
        b.disabled = true;
        note.dataset.ton = "";
        note.textContent = "Localisation…";
        navigator.geolocation.getCurrentPosition((pos) => {
          b.disabled = false;
          const { latitude: la, longitude: lo } = pos.coords;
          let best = null, dmin = Infinity;
          const cosL = Math.cos(la * DEG);
          for (const c of DONNEES.communes) {
            const dx = (c[3] - lo) * cosL, dy = c[2] - la;
            const d2 = dx * dx + dy * dy;
            if (d2 < dmin) {
              dmin = d2;
              best = c;
            }
          }
          const km = Math.sqrt(dmin) * 111;
          if (!best || km > 40) {
            choisirLieu(["Ma position", `${la.toFixed(2)}, ${lo.toFixed(2)}`, la, lo, etat.lieu.bortle]);
            note.dataset.ton = "alerte";
            note.textContent = "Hors de la base des communes françaises : le Bortle actuel est conservé, à ajuster selon votre site.";
          } else {
            choisirLieu(best);
            note.dataset.ton = "ok";
            note.textContent = `Commune la plus proche : ${best[0]} (${Math.round(km)} km).`;
          }
        }, (err) => {
          b.disabled = false;
          note.dataset.ton = "alerte";
          note.textContent = err.code === 1 ? "Localisation refusée." : "Position introuvable.";
        }, { enableHighAccuracy: false, timeout: 15e3, maximumAge: 6e5 });
      }
    });
    return el("div", { class: "champ-position" }, [b, note]);
  }
