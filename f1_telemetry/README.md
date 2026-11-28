---
title: Télémétrie F1
emoji: 🏁
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Dashboard télémétrie F1

Tableau de bord personnel pour analyser en différé les sessions de Formule 1 :
télémétrie, rythme de course et stratégie. Fonctionne sur ordinateur et sur mobile (dès 360 px).

> Usage personnel, non commercial. Aucun logo ni marque F1. Données : [OpenF1](https://openf1.org) (par défaut) ou [FastF1](https://docs.fastf1.dev/).

## Fonctionnalités

| N° | Fonctionnalité | État |
|----|----------------|------|
| F1 | Filtres globaux (année, GP, session, écuries, pilotes ; une écurie présélectionne ses 2 pilotes) | ✅ |
| F2 | Lecture au point : survol (souris) ou toucher et curseur glissant (mobile) → vitesse, rapport, accélérateur, frein, DRS, écart | ✅ |
| F3 | Comparaison de 2–3 tours à distance égale : vitesse, accélérateur, frein, rapport, écart cumulé, tracé coloré par mini-secteur | ✅ |
| F4 | Rythme : temps au tour colorés par pneu, SC/VSC, tours d'entrée et de sortie des stands et 1er tour masqués par défaut, moyenne par relais | ✅ |
| F5 | Stratégie : frise des relais et arrêts, positions tour par tour | ✅ |
| F6 | Accès protégé par mot de passe | ✅ |
| F7 | Comparaison entre sessions | ⏳ V1.1 |
| F8 | Météo (air, piste, pluie) pour la session et le tour comparé | ✅ (filtre « sessions sous la pluie » : ⏳) |
| F9 | Préchargement de saison (`scripts/preload.py`) | ✅ (script, à planifier) |
| F10 | Replay animé (×1 à ×20, mouvement lissé) | ✅ version simple |

Une session **Démo** synthétique (circuit, pilotes et écuries fictifs) permet d'essayer
l'appli sans accès aux serveurs F1. Choisir l'année « Démo ».

### Exemple : « où Norris a-t-il perdu sa pole ? »
1. Année, Grand Prix, session **Qualifications** : le poleman et le 2ᵉ sont présélectionnés
   (vérifié sur Monaco 2024 : Leclerc 1:10.270, Piastri +0,154 s).
2. Onglet **Comparaison** : la courbe d'**écart** monte là où le pilote perd du temps ;
   le **tracé** montre qui est le plus rapide sur chaque mini-secteur.
3. Survolez la zone (ou faites glisser le curseur sur mobile) : vitesse, freinage, rapport et DRS au point près.

## Lancer en local

```bash
cd f1_telemetry
pip install -r requirements.txt
ALLOW_NO_AUTH=1 python app.py           # http://localhost:7860, sans mot de passe
# ou avec mot de passe :
APP_PASSWORD='un-mot-de-passe' python app.py
```

Tests (calculs d'écart, de rythme, stratégie, nettoyage FastF1) :

```bash
python -m pytest -q tests
```

## Configuration (variables d'environnement)

| Variable | Rôle | Défaut |
|----------|------|--------|
| `APP_PASSWORD` | Mot de passe (**obligatoire** en ligne, à mettre en *secret* chez l'hébergeur) | — |
| `APP_USERNAME` | Identifiant | `admin` |
| `SECRET_KEY` | Clé de session Flask (secret) | aléatoire |
| `ALLOW_NO_AUTH` | `1` = pas de mot de passe (local uniquement) | `0` |
| `DATA_SOURCE` | `openf1` ou `fastf1` | `fastf1` si `F1_USERNAME` est défini, sinon `openf1` |
| `F1_USERNAME` / `F1_PASSWORD` | Compte F1 avec abonnement F1 TV, requis par FastF1 (secrets) | — |
| `DATA_DIR` | Fichiers Parquet nettoyés | `storage/parquet` |
| `FASTF1_CACHE_DIR` | Cache brut FastF1 | `storage/fastf1_cache` |
| `DEFAULT_YEAR` | Année ouverte au démarrage (`2025`, `demo`…) | saison en cours |
| `DEMO_ENABLED` | Proposer la session Démo | `1` |
| `MAX_COMPARED_DRIVERS` | Pilotes comparés au maximum | `3` |
| `MINISECTORS` | Nombre de mini-secteurs | `25` |

Sans `APP_PASSWORD` ni `ALLOW_NO_AUTH=1`, l'appli refuse de démarrer : aucun secret n'est dans le code.

## Données

### Source
Depuis 2025, les serveurs de chronométrage F1 exigent un compte avec **abonnement F1 TV**
(payant) : FastF1 3.9 ne fonctionne plus sans identifiants. Pour rester à 0 €, la source par
défaut est **OpenF1** (API gratuite pour l'historique) : tours, secteurs, pneus, arrêts,
positions, météo, direction de course (SC, VSC, drapeau rouge, tours supprimés) et télémétrie
(≈ 3,7 Hz) — **mais seulement depuis 2023**. Avec un abonnement F1 TV, définir `F1_USERNAME`
et `F1_PASSWORD` (secrets) bascule sur FastF1 (télémétrie depuis 2018). Les deux sources
produisent exactement le même format : les vues ne changent pas.

Limites d'OpenF1 : pas de numéros de virages (l'orientation du circuit est calculée
automatiquement) ; quelques secondes d'écart possibles sur les bornes de tour.

### Chargement
- **Chargement à la demande** : au premier accès, la session est téléchargée (message de
  progression, ≈ 1 min 45 avec OpenF1 : 2 requêtes par pilote), nettoyée puis stockée en **Parquet**
  (`DATA_DIR/<année>/<GP>/<session>/`). Les accès suivants lisent le Parquet (≈ 1 s), puis
  la mémoire (3 dernières sessions).
- **Préchargement (F9)** : `python scripts/preload.py 2025` (qualifs, sprints, courses) ;
  `--last` pour le dernier GP seulement, `--practice` pour ajouter les essais libres,
  `--size` pour mesurer le volume. À planifier après chaque GP (cron de l'hébergeur, ou
  GitHub Actions si le stockage est accessible depuis l'Action).
- **Volume mesuré** (Monaco 2024, OpenF1) : qualifs 6 Mo, course 14 Mo. Une saison
  (≈ 24 GP, qualifs + course + sprints) ≈ **0,5 Go** ; ≈ 1 Go avec les essais libres.
- Toutes les durées sont en secondes, distances en mètres, vitesses en km/h.

### Règle de comparaison
Les pilotes sont comparés **à la même distance parcourue dans le tour**, pas au même instant.
Chaque tour est ramené à la longueur moyenne des tours comparés (pour absorber les écarts de
trajectoire), puis rééchantillonné sur une grille commune. L'écart au point *d* vaut
`temps_pilote(d) − temps_référence(d)` (référence = 1er pilote choisi) ; en fin de tour il vaut
exactement la différence des temps au tour.

## Architecture

```
f1_telemetry/
├── app.py               # appli Dash, mot de passe, onglets
├── config.py            # configuration par variables d'environnement
├── data/                # DONNÉES
│   ├── model.py         #   format normalisé (SessionData) commun à toutes les sources
│   ├── openf1_source.py #   chargement + nettoyage OpenF1 (source par défaut, gratuite)
│   ├── fastf1_source.py #   chargement + nettoyage FastF1 (abonnement F1 TV)
│   ├── processing.py    #   découpage de la télémétrie par tour (commun aux sources)
│   ├── demo_source.py   #   session synthétique
│   ├── store.py         #   Parquet
│   ├── repository.py    #   mémoire → Parquet → source
│   └── colors.py        #   couleurs écuries (2 nuances) et pneus
├── analysis/            # CALCULS (testés)
│   ├── telemetry.py     #   distance commune, écart cumulé, mini-secteurs
│   ├── pace.py          #   tours représentatifs, moyennes par relais
│   └── strategy.py      #   relais, arrêts, positions
├── views/               # VUES (filtres, comparaison, rythme, stratégie, replay)
├── assets/              # thème sombre, JS du curseur et du replay (exécutés dans le navigateur)
├── scripts/preload.py   # préchargement de saison
└── tests/
```

Le futur **module direct (V3)** n'aura qu'à produire un `SessionData` : les vues ne changent pas.
Le survol et le replay tournent dans le navigateur (`assets/telemetry.js`) : pas d'aller-retour
serveur à chaque mouvement de souris.

## Hébergement (gratuit)

L'image `Dockerfile` fonctionne partout (port `7860`, données dans `/data`).

| Hébergeur | Disque persistant | Mise en veille | Mémoire | Remarque |
|-----------|------------------|----------------|---------|----------|
| **Oracle Cloud Always Free** (VM ARM) | ✅ jusqu'à 200 Go | ❌ jamais | ✅ jusqu'à 24 Go | Meilleur sur les 3 critères ; installation plus technique (Docker + Caddy pour le HTTPS) |
| Hugging Face Spaces (Docker) | ❌ (disque perdu au redémarrage ; stockage persistant payant) | après 48 h sans visite | 16 Go | Le plus simple : pousser ce dossier dans un Space |
| Render (free) | ❌ | après 15 min | 512 Mo | Mémoire trop juste pour FastF1 |
| Google Cloud Run | ❌ (sauf bucket monté) | à chaque inactivité | configurable | Démarrage à froid à chaque visite |

**Recommandation** : Oracle Cloud Always Free pour l'usage cible (données préchargées,
pas de veille) ; Hugging Face Spaces pour démarrer en 5 minutes :

1. Créer un Space (SDK **Docker**, privé), y pousser le contenu de `f1_telemetry/`.
2. *Settings → Variables and secrets* : ajouter le secret `APP_PASSWORD` (et `SECRET_KEY`).
3. Le HTTPS est fourni par l'hébergeur.

## Points ouverts tranchés par défaut

- **Pilotes comparés** : 3 au maximum (`MAX_COMPARED_DRIVERS`).
- **Essais libres** : chargés à la demande ; préchargement seulement avec `--practice`.
- **Années** : télémétrie depuis 2023 avec OpenF1 (2018 avec FastF1 + F1 TV) ; les résultats historiques (Jolpica, depuis 1950) ne sont pas encore intégrés.
- **Volume d'une saison** : ≈ 0,5 Go (1 Go avec essais libres), mesuré sur données réelles.
