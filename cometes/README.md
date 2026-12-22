# Diagramme d'observabilité des comètes

Application Windows locale. Elle lit les éléments orbitaux au JPL, calcule la position de la
comète par le modèle képlérien, trouve l'instant de chaque passage à 0°, 10°, … 80° de hauteur
pour un site donné par son nom, et compose seule le diagramme.

![19P/Borrelly depuis Prisches](exemple_19P.png)

## Installation

- **Avec Python 3.10 ou plus récent** : double-cliquer sur `Lancer_Cometes.bat` (à la racine du
  dépôt). La première fois, il installe les modules nécessaires.
- **Sans Python** : sur GitHub, onglet *Actions* → *Application comètes (Windows)* → dernière
  exécution réussie → *Artifacts* → `DiagrammeCometes-Windows`. L'archive contient
  `DiagrammeCometes.exe`. Il n'est pas signé : Windows peut afficher un avertissement au premier
  lancement.

Une connexion Internet est nécessaire pour lire le JPL et chercher un lieu. Les derniers éléments
lus restent utilisables hors ligne.

## Utilisation

1. Choisir une comète. La liste montre celles « du moment » (magnitude calculée pour aujourd'hui) ;
   la recherche porte sur toutes les comètes du JPL.
2. Taper le nom du site (ou `latitude, longitude`), la période, et si besoin un nom
   d'observatoire et un logo.
3. *Tracer le diagramme*. Le survol donne hauteur, azimut, AD, déclinaison et magnitude.
4. Exporter en PNG, PDF ou SVG, et les tableaux en CSV pour Excel.

En ligne de commande :

    python comete_app.py --comete 19P --site Prisches --du 2028-12-01 --au 2029-04-01 --image 19P.png --csv 19P.csv

## Lire le diagramme

- Une ligne par nuit, à la date du **soir**, de midi à midi. Heures en **TU**. Le centre est le
  minuit local, arrondi à l'heure : 00h TU en France, une autre heure pour un site lointain.
- La courbe de magnitude utilise sa propre échelle, indiquée au-dessus du cadre.

## Méthode

- **Éléments** : JPL SBDB pour la liste, puis JPL Horizons pour les éléments osculateurs au milieu
  de la période. Les perturbations planétaires jusqu'à cette date sont donc comprises.
- **Position** : équation de Kepler en variable universelle (ellipse, parabole, hyperbole),
  temps de lumière, précession. Soleil et Lune d'après Meeus.
- **Instants** : recherche par pas de 5 minutes, puis dichotomie.
- **Précision** : écart de 0,01° environ avec les éphémérides Horizons sur sept essais
  (périodes de 4 à 12 mois). Il augmente si la période est longue ou si la comète frôle une planète.
- **Hauteur** : géométrique, sans réfraction (celle-ci relève l'astre d'environ 0,5° à l'horizon).
- **Magnitude** : `m = M1 + 5 log Δ + K1 log r`, avec les M1 et K1 du JPL. Ils peuvent s'écarter
  de plusieurs magnitudes de l'éclat observé ; ils se corrigent dans la fenêtre ou avec
  `--m1` et `--k1`.

Tests : `python -m pytest tests/test_cometes.py`
