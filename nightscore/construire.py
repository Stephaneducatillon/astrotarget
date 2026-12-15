#!/usr/bin/env python3
"""Construit NightScore Météo à partir de NightScore (version hors ligne).

Usage : python3 construire.py nightscore.html nightscore_meteo.html

Le fichier d'origine embarque catalogues, polices et bibliothèque astronomique
(2,7 Mo). Plutôt que de dupliquer ce contenu dans le dépôt sous une autre
forme, ce script applique une série de remplacements ciblés : chaque morceau
remplacé doit apparaître exactement une fois, sinon la construction échoue.
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent


def remplace(texte, ancien, nouveau, nom):
    n = texte.count(ancien)
    if n != 1:
        sys.exit(f"[{nom}] trouvé {n} fois au lieu d'une")
    return texte.replace(ancien, nouveau)


def main(src, dst):
    t = Path(src).read_text(encoding="utf-8")
    js = (ICI / "meteo.js").read_text(encoding="utf-8")
    css = (ICI / "meteo.css").read_text(encoding="utf-8")
    rail = (ICI / "rail_ciel.js").read_text(encoding="utf-8")

    # ── En-tête ────────────────────────────────────────────────────────────
    t = remplace(t, "<title>NightScore</title>", "<title>NightScore Météo</title>", "titre")
    t = remplace(
        t,
        "Planificateur d'observation astronomique. Fonctionne sans connexion.",
        "Planificateur d'observation astronomique avec prévision météo heure par heure (Open-Meteo).",
        "description",
    )
    t = remplace(t, "</style>\n</head>", css + "\n</style>\n</head>", "css")
    t = remplace(
        t,
        '<span class="version">planificateur d\'observation</span>',
        '<span class="version">planificateur d\'observation · météo en direct</span>',
        "sous-titre",
    )

    # ── Page : bande de nuit et nuits à venir ─────────────────────────────
    t = remplace(
        t,
        """        <p>La nuit du coucher au lever, avec vos conditions placées dessus.
           Plus la bande est sombre, plus le ciel donne ce qu'il peut.</p>""",
        """        <p>La nuit du coucher au lever, avec la prévision météo heure par heure.
           Plus c'est sombre, plus le ciel donne ce qu'il peut. Cliquez sur une
           heure pour vous y placer.</p>""",
        "intitulé bande",
    )
    t = remplace(
        t,
        """    <section class="cibles">""",
        """    <section class="nuits">
      <div class="nuits-tete">
        <h2>Les nuits à venir</h2>
        <span class="aide-nuits">nuages, turbulence et Lune pendant la nuit noire</span>
      </div>
      <div id="liste-nuits"></div>
    </section>

    <section class="cibles">""",
        "section nuits",
    )

    # ── Correction : la turbulence était comptée à l'envers ───────────────
    # 1 = très stable, 5 = très agité : un ciel stable doit rapporter 100.
    t = remplace(t, "seeing: (seeing - 1) / 4 * 100,", "seeing: (5 - seeing) / 4 * 100,", "seeing visuel")
    t = remplace(
        t,
        "seeing: Math.pow((seeing - 1) / 4, 0.7) * 100,",
        "seeing: Math.pow((5 - seeing) / 4, 0.7) * 100,",
        "seeing photo",
    )

    # ── État ──────────────────────────────────────────────────────────────
    t = remplace(
        t,
        """    meteoSource: "manuelle",
    // 'manuelle' | 'releve'
""",
        """    meteoAuto: true,
    // true : nuages et turbulence suivent la prévision à l'heure choisie
    prevision: null,
    // { recu: Date, perime: bool, heures: [{ t, nuages, bas, ... }] }
    previsionEtat: "attente",
    // 'attente' | 'charge' | 'ok' | 'erreur'
    previsionMsg: "",
""",
        "état",
    )

    # ── Calcul : la prévision alimente le score ───────────────────────────
    t = remplace(
        t,
        "    const meteo = { nuages: etat.nuages, seeing: etat.seeing };\n",
        "    appliquePrevision();\n    const meteo = { nuages: etat.nuages, seeing: etat.seeing };\n",
        "calculer",
    )
    t = remplace(
        t,
        "    hote.append(bande);\n    const noirDe = c.astroFin, noirA = c.astroDebut;",
        "    hote.append(bande);\n    hote.append(rangeesMeteo(t0, t1));\n    const noirDe = c.astroFin, noirA = c.astroDebut;",
        "bande météo",
    )
    t = remplace(
        t,
        """  function dessiner() {
    dessineBarre();
    dessineBande();
    dessineCibles();
  }""",
        """  function dessiner() {
    dessineBarre();
    dessineBande();
    dessineNuits();
    dessineCibles();
    majRailMeteo();
  }""",
        "dessiner",
    )

    # ── Rail : lieu (géolocalisation + recharge météo) ────────────────────
    t = remplace(
        t,
        """      majBortle();
      majLimite();
      etat.ouvert = null;
      calculer();
    };
    champCherche.addEventListener("input", chercher);""",
        """      majBortle();
      majLimite();
      etat.ouvert = null;
      calculer();
      chargePrevision();
    };
    choisirLieu = appliquer;
    champCherche.addEventListener("input", chercher);""",
        "appliquer lieu",
    )
    t = remplace(
        t,
        """      el("div", { class: "champ cherche" }, [champCherche, resultats]),
      el("div", { class: "bortle", id: "bortle-ligne" }, [bortleCarre, bortleTexte])
    ]));""",
        """      el("div", { class: "champ cherche" }, [champCherche, resultats]),
      el("div", { class: "bortle", id: "bortle-ligne" }, [bortleCarre, bortleTexte]),
      boutonPosition()
    ]));""",
        "bouton position",
    )

    # ── Rail : champs de date accessibles depuis la bande ─────────────────
    t = remplace(
        t,
        """    champDate.addEventListener("change", relire);
    champHeure.addEventListener("change", relire);""",
        """    champDate.addEventListener("change", relire);
    champHeure.addEventListener("change", relire);
    majChampsQuand = () => {
      const x = etat.date;
      champDate.value = `${x.getFullYear()}-${String(x.getMonth() + 1).padStart(2, "0")}-${String(x.getDate()).padStart(2, "0")}`;
      champHeure.value = hhmm(x);
    };""",
        "champs quand",
    )

    # ── Rail : bloc « Ciel » remplacé ─────────────────────────────────────
    debut = t.index('    const valNuages = el("span", { class: "valeur", text: `${etat.nuages} %` });')
    fin = t.index("    majNoteMeteo();\n    const choixProfil")
    fin += len("    majNoteMeteo();\n")
    t = t[:debut] + rail + t[fin:]

    # ── Ancien relevé ponctuel → prévision horaire complète ───────────────
    debut = t.index("  async function releveMeteo() {")
    fin = t.index("  function brancheVision() {")
    t = t[:debut] + js + t[fin:]

    # ── Démarrage ─────────────────────────────────────────────────────────
    t = remplace(
        t,
        """    brancheVision();
    construireRail();
    calculer();
  }""",
        """    brancheVision();
    construireRail();
    calculer();
    chargePrevision();
    // La prévision Open-Meteo est rafraîchie toutes les heures environ.
    setInterval(() => chargePrevision(), 30 * 6e4);
  }""",
        "démarrer",
    )

    Path(dst).write_text(t, encoding="utf-8")
    print(f"écrit {dst} ({len(t.encode('utf-8')) / 1e6:.2f} Mo)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
