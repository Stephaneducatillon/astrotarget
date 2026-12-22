# Planétarium

Le ciel nocturne vu de votre position, dans le navigateur : 5 044 étoiles, 88 constellations,
planètes, Lune et sa phase, Voie lactée et 110 objets Messier.

- **Ordinateur** : glisser à la souris pour se déplacer, molette pour zoomer, clic sur un astre pour sa fiche. Flèches, `+` et `−` au clavier.
- **Téléphone** : « Suivre le téléphone », puis le pointer vers le ciel. Glisser du doigt recale la boussole.

## Lancer

Sur l'ordinateur, depuis la racine du dépôt : `python -m http.server 8000`, puis http://localhost:8000/planetarium/

Sur téléphone, les capteurs et la position exigent une adresse **https**. Le dossier est un site statique :
avec GitHub Pages (Settings → Pages → Deploy from a branch), il est servi à
`https://<compte>.github.io/astrotarget/planetarium/`.

## Fichiers

- `astro.js` : calculs (temps sidéral, précession, planètes, Lune, orientation du téléphone).
- `app.js` : affichage et commandes.
- `data.js` : catalogues, générés par `build_data.py`.

Précision : quelques minutes d'arc entre 1850 et 2050. La réfraction atmosphérique n'est pas prise en compte
pour la hauteur affichée.

Étoiles, constellations et Voie lactée : [d3-celestial](https://github.com/ofrohn/d3-celestial), © 2015 Olaf Frohn, licence BSD-3 (`LICENSE-d3-celestial`).
