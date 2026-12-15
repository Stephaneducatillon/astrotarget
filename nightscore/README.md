# NightScore Météo

Même planificateur d'observation que NightScore (catalogues Messier, Caldwell,
NGC/IC, communes françaises avec Bortle, score visuel et smart telescope,
vision nocturne), avec la météo récupérée en ligne sur
[Open-Meteo](https://open-meteo.com) (gratuit, sans clé).

Ouvrir `nightscore_meteo.html` dans un navigateur : tout tient dans ce fichier.

## Ce que la météo en ligne ajoute

- **Prévision horaire automatique** dès l'ouverture et à chaque changement de
  lieu (9 jours : la veille et les 8 suivants), rafraîchie toutes les 30 min.
- **Le score suit la prévision** à l'heure choisie : couverture nuageuse
  « effective » (nuages + brume due à l'humidité + visibilité réduite) et
  turbulence estimée d'après le courant-jet (vent à 250 hPa) et le vent au sol.
  Bouger un curseur repasse en saisie manuelle ; un bouton revient à la prévision.
- **Bande de nuit** doublée de deux rangées heure par heure : nuages et
  turbulence. Un clic sur une heure s'y place.
- **Les nuits à venir** : une note par nuit (nuages, Lune, turbulence pendant la
  nuit noire), la meilleure signalée, avec drapeaux pluie / buée et l'heure idéale.
- **Détail à l'heure choisie** : nuages bas/moyens/hauts, température, point de
  rosée, humidité, pluie, vent et rafales, courant-jet, visibilité, avec alertes
  (buée, pluie, rafales, voile de cirrus, gel).
- **« Utiliser ma position »** : géolocalisation puis commune la plus proche
  (pour son Bortle).
- **Hors ligne** : la dernière prévision reçue est gardée dans le navigateur et
  réutilisée en le signalant.

Correction au passage : dans l'original, la turbulence comptait à l'envers dans
le score (« très stable » rapportait 0 point, « très agité » 100).

## Reconstruire

`nightscore.html` est l'application d'origine. Les ajouts sont dans
`meteo.js`, `rail_ciel.js` et `meteo.css` ; `construire.py` les greffe :

    python3 construire.py nightscore.html nightscore_meteo.html
