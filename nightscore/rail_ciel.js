    // ── Bloc « Ciel » : la prévision pilote, les curseurs reprennent la main
    const SEEING = ["", "très stable", "bon", "moyen", "agité", "très agité"];
    const valNuages = el("span", { class: "valeur" });
    const curNuages = el("input", { type: "range", min: "0", max: "100", step: "1" });
    curNuages.addEventListener("input", () => {
      etat.nuages = Number(curNuages.value);
      etat.meteoAuto = false;
      calculer();
    });
    const valSeeing = el("span", { class: "valeur" });
    const curSeeing = el("input", { type: "range", min: "1", max: "5", step: "1" });
    curSeeing.addEventListener("input", () => {
      etat.seeing = Number(curSeeing.value);
      etat.meteoAuto = false;
      calculer();
    });
    const sourceMeteo = el("p", { class: "source-meteo" });
    const grilleMeteo = el("div", { class: "grille-meteo" });
    const alertesMeteo = el("div", { class: "alertes-meteo" });
    const noteMeteo = el("p", { class: "note-meteo" });
    const boutonAuto = el("button", {
      class: "bouton principal",
      text: "Revenir à la prévision",
      onclick: () => {
        etat.meteoAuto = true;
        calculer();
      }
    });
    const boutonMeteo = el("button", {
      class: "bouton",
      text: "Actualiser la prévision",
      onclick: async (ev) => {
        const b = ev.target;
        b.disabled = true;
        try {
          await chargePrevision(true);
        } finally {
          b.disabled = false;
        }
      }
    });
    const ligne = (libelle, valeur, titre) => el("div", { class: "case", title: titre ?? null }, [
      el("span", { class: "lib", text: libelle }),
      el("b", { text: valeur })
    ]);
    majRailMeteo = () => {
      curNuages.value = String(Math.round(etat.nuages));
      valNuages.textContent = `${Math.round(etat.nuages)} %`;
      curSeeing.value = String(etat.seeing);
      valSeeing.textContent = SEEING[etat.seeing];
      const h = meteoA(etat.date);
      boutonAuto.style.display = !etat.meteoAuto && h ? "" : "none";
      grilleMeteo.textContent = "";
      alertesMeteo.textContent = "";
      if (h) {
        const r = (v, u = "") => v === null || v === void 0 || Number.isNaN(v) ? "—" : `${Math.round(v)}${u}`;
        grilleMeteo.append(
          ligne("Nuages", r(h.nuages, " %"), "Couverture nuageuse totale prévue"),
          ligne("bas · moy. · hauts", `${r(h.bas)} · ${r(h.moyen)} · ${r(h.haut)} %`, "Nuages bas (< 3 km), moyens (3-8 km) et hauts (> 8 km, cirrus)"),
          ligne("Température", r(h.temp, " °C")),
          ligne("Point de rosée", r(h.rosee, " °C"), "En dessous, l'humidité se condense sur les optiques"),
          ligne("Humidité", r(h.humidite, " %")),
          ligne("Pluie", r(h.pluie, " %"), "Probabilité de précipitations"),
          ligne("Vent au sol", `${r(h.vent)} km/h`, `Rafales ${r(h.rafales)} km/h`),
          ligne("Courant-jet", h.jet === null || h.jet === void 0 ? "—" : `${r(h.jet)} km/h`, "Vent à 250 hPa (~10 km) : le principal moteur de la turbulence"),
          ligne("Transparence", `${r(100 - nuagesEffectifs(h))} %`, "Ciel dégagé, corrigé de l'humidité et de la visibilité"),
          ligne("Visibilité", h.visi === null || h.visi === void 0 ? "—" : `${r(h.visi / 1e3)} km`)
        );
        for (const [texte, ton] of alertesPour(h)) {
          alertesMeteo.append(el("p", { class: "alerte-meteo", "data-ton": ton, text: texte }));
        }
      }
      sourceMeteo.dataset.ton = "";
      noteMeteo.dataset.ton = "";
      noteMeteo.textContent = "";
      const p = etat.prevision;
      if (etat.previsionEtat === "charge" && !p) {
        sourceMeteo.textContent = "Chargement de la prévision Open-Meteo…";
      } else if (!p) {
        sourceMeteo.dataset.ton = "alerte";
        sourceMeteo.textContent = etat.previsionEtat === "erreur" ? `Prévision indisponible (${etat.previsionMsg}). Réglez les curseurs à la main.` : "Pas encore de prévision.";
      } else if (!h) {
        sourceMeteo.dataset.ton = "alerte";
        sourceMeteo.textContent = "L’heure choisie sort de la période couverte par la prévision (environ 8 jours) : curseurs à votre main.";
      } else {
        const quand = etat.date.toLocaleDateString("fr-FR", { weekday: "short", day: "numeric", month: "short" });
        sourceMeteo.dataset.ton = p.perime ? "alerte" : "ok";
        sourceMeteo.textContent = `Prévision Open-Meteo pour ${quand}, ${hhmm(etat.date)}` + (p.perime ? ` — dernière connue, reçue le ${p.recu.toLocaleDateString("fr-FR")} à ${hhmm(p.recu)} (hors ligne).` : ` — reçue à ${hhmm(p.recu)}.`);
      }
      if (h && !etat.meteoAuto) {
        noteMeteo.textContent = "Curseurs réglés à la main : le score les utilise à la place de la prévision. Sur le terrain, votre œil juge mieux la turbulence que n’importe quel modèle.";
      } else if (h) {
        noteMeteo.textContent = "La turbulence est estimée d’après le courant-jet et le vent au sol. Bougez un curseur pour imposer votre propre jugement.";
      }
    };
    rail.append(el("div", { class: "bloc" }, [
      el("h2", { text: "Ciel" }),
      sourceMeteo,
      grilleMeteo,
      alertesMeteo,
      el("div", { class: "champ" }, [
        el("label", { text: "Couverture nuageuse effective" }),
        el("div", { class: "glissiere" }, [curNuages, valNuages])
      ]),
      el("div", { class: "champ" }, [
        el("label", { text: "Turbulence" }),
        el("div", { class: "glissiere" }, [curSeeing, valSeeing])
      ]),
      boutonAuto,
      boutonMeteo,
      noteMeteo
    ]));
