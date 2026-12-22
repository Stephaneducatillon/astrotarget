# Transit ISS

Trouve quand et où voir l'ISS (ou un autre satellite) passer devant le Soleil ou la Lune.
L'application s'ouvre dans le navigateur mais tourne sur votre PC Windows.

## Installation (Windows 10 ou 11)

1. Téléchargez le projet (bouton **Code > Download ZIP** sur GitHub) et **extrayez** le ZIP.
2. Ouvrez le dossier `iss_transit` et double-cliquez sur `installer.bat`.
   Si Windows affiche un avertissement, choisissez « Informations complémentaires » puis « Exécuter quand même ».
3. Si Python manque, l'installateur propose de l'installer. Relancez ensuite `installer.bat`.

Lancez ensuite l'application avec le raccourci **Transit ISS** du Bureau. Une fenêtre réduite reste
dans la barre des tâches : fermez-la pour arrêter l'application.
Pour désinstaller, fermez l'application puis lancez `desinstaller.bat`.

Sans installation : `lancer.bat` démarre l'application depuis le dossier.

## Utilisation

1. Indiquez votre lieu : recherche, position du PC, coordonnées ou clic sur la carte.
2. Réglez la période et la distance que vous acceptez de parcourir, puis **Calculer les transits**.
3. Choisissez un transit. La carte montre la ligne centrale (rouge) et la bande où il est visible.

**Soleil : n'observez jamais sans filtre solaire adapté placé devant l'objectif.**

## Précision

L'orbite de l'ISS change (freinage atmosphérique, manœuvres). Recalculez la veille et le jour même ;
au-delà d'une dizaine de jours, les résultats sont indicatifs. Réglez l'horloge du PC sur Internet.

## Données et connexion

Internet sert à récupérer les orbites (CelesTrak, sinon tle.ivanstanojevic.me), le fond de carte
(OpenStreetMap), et les lieux, altitudes et nuages (Open-Meteo, qui reçoit les coordonnées choisies).
Hors connexion, le calcul utilise la dernière orbite enregistrée.

## Développement

`python serveur.py` puis http://127.0.0.1:8765

    node --test tests/test_engine.js
    python -m unittest discover tests

Bibliothèques incluses dans `web/vendor` : satellite.js, Astronomy Engine (MIT), Leaflet (BSD-2).
