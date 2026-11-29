# ISS Transit — application Android

Prévoit, pour les **15 prochains jours**, les transits de la Station spatiale internationale (ISS) devant la **Lune** et le **Soleil** autour de votre position GPS, et indique **où vous placer** et **à quelle heure** pour les photographier avec votre instrument (smart télescope, appareil photo, télescope).

## Installer l'APK

1. Sur le smartphone ou la tablette, ouvrez la page **Releases** du dépôt GitHub (dernière version `ISS Transit 1.0.x`).
2. Touchez **`ISS-Transit.apk`** pour le télécharger, puis ouvrez-le.
3. Android demande d'autoriser l'installation d'applications depuis le navigateur : acceptez.
4. Au premier lancement, autorisez l'accès à la position.

Chaque version est signée avec la même clé : une nouvelle version s'installe par-dessus l'ancienne.

## Utilisation

1. **Position** : bouton GPS (ou saisie manuelle), et distance maximale que vous acceptez de parcourir (5 à 300 km).
2. **Instrument** : Seestar S50/S30, Dwarf, Vespera, eVscope, appareil photo + téléobjectif, télescope + caméra, ou personnalisé (focale, capteur, pixels, Barlow).
3. **Cible** : Soleil et/ou Lune, hauteur minimale.
4. **Chercher** : la liste des transits s'affiche. Chaque transit indique :
   - l'heure exacte (au dixième de seconde) et la durée du passage ;
   - si le transit est visible d'où vous êtes, sinon la distance et la direction du point le plus proche de la **ligne centrale** ;
   - une carte avec la ligne centrale (rouge) et la bande de visibilité (bleu), plus un bouton d'itinéraire ;
   - la hauteur/azimut de l'astre, la taille de l'ISS et de l'astre en pixels sur votre capteur, la pose maximale conseillée et une simulation du champ.

> Les orbites de l'ISS changent (manœuvres, freinage atmosphérique) : refaites le calcul la veille et le jour J.
> ⚠️ Ne visez jamais le Soleil sans filtre solaire certifié.

## Fonctionnement

Tout le calcul est fait dans le téléphone :

- éléments orbitaux (TLE) téléchargés depuis CelesTrak (secours : ARISS, TLE API ; saisie manuelle possible) ;
- propagation SGP4 avec `satellite.js`, positions du Soleil et de la Lune avec `astronomy-engine` ;
- pour chaque instant, la droite *centre de l'astre → ISS* est prolongée jusqu'à l'ellipsoïde WGS84 : son point d'impact décrit la ligne centrale ; on cherche le point le plus proche de vous, puis on calcule largeur de bande, durée et angles.

## Développement

```bash
npm install
npm test            # auto-test géométrique du moteur
npm run build       # construit www/app.js
npx cap sync android
cd android && ./gradlew assembleDebug   # nécessite le SDK Android
```

L'APK est compilé automatiquement par GitHub Actions (`.github/workflows/iss-transit-apk.yml`) à chaque modification du dossier `iss_transit_app/`, puis publié dans les Releases.
