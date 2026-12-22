# Carte de ma Lune

Déposez une photo de la Lune : l'application reconnaît son orientation, quelle que soit
la phase, et inscrit dessus les points cardinaux, les sites des missions, les mers,
les montagnes et les cratères. Le résultat s'enregistre en PDF ou en PNG.

## Utilisation

- **Windows** : téléchargez les deux fichiers du dossier `windows/` dans un même dossier,
  puis double-cliquez sur `CarteDeMaLune.bat`. L'application s'ouvre dans sa propre fenêtre
  (elle utilise Microsoft Edge, présent sur Windows 10 et 11). Rien à installer, aucune connexion.
- **Navigateur** : ouvrez `windows/CarteDeMaLune.html`, ou hébergez le dossier `lune/`
  sur n'importe quel serveur statique (GitHub Pages par exemple).

La photo n'est jamais envoyée : tout le calcul se fait dans la page.
Formats lus : JPEG, PNG, WebP, BMP. Convertissez d'abord les TIFF, FITS, RAW et HEIC.

## Fonctionnement

1. Le bord éclairé de la Lune donne le centre et le rayon du disque.
2. Une Lune de synthèse (albédo et relief NASA LRO) est comparée à la photo pour toutes les
   orientations et tous les éclairages, image normale ou en miroir.
3. Un réglage fin retrouve la libration, puis les noms de l'UAI sont projetés sur la photo.

## Limites

- Gros plan sans bord visible : placez le disque à la main (« Corriger le calage »), puis relancez l'analyse.
- Croissant très fin : quelques degrés d'erreur possibles, à corriger avec les curseurs.
- Est et ouest sont ceux de la Lune (convention UAI), inverses de ceux du ciel.
- Les missions s'arrêtent fin 2025 : complétez `js/missions.js` pour les suivantes.

## Développement

Pas de dépendance à installer. `index.html` s'ouvre directement ; après une modification,
`python outils/assembler.py` régénère le fichier unique de `windows/`.
`outils/construire_donnees.py` régénère `js/donnees.js`.

Sources : nomenclature UAI / USGS ; cartes NASA LRO ; [jsPDF](https://github.com/parallax/jsPDF) 2.5.2 (MIT).
