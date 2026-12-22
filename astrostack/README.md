# AstroStack

Empilement et traitement de photos du ciel profond, sur votre ordinateur. Rien n'est envoyé sur Internet et tout se fait à la souris.

## Lancer

**Application autonome (Windows), sans installer Python.** Sur la page GitHub du projet : onglet *Actions* → *AstroStack* → dernière exécution réussie → *Artifacts* → `AstroStack-Windows`. Décompressez, puis double-cliquez sur `AstroStack`. L'application n'est pas signée : au premier lancement, Windows demande « Informations complémentaires → Exécuter quand même ».

**Ou depuis ce dossier**, avec [Python](https://www.python.org/downloads/) 3.10 ou plus récent : double-cliquez sur `Lancer AstroStack.bat` (Windows) ou `Lancer AstroStack.command` (macOS, Linux). Le premier lancement télécharge les composants.

Le tout premier calcul dure environ une minute de plus : le moteur s'optimise pour votre processeur.

## Utiliser

1. **Images** : glissez le dossier de votre nuit. Brutes, darks, flats et bias sont triés d'après les en-têtes FITS ou les noms de fichiers et de dossiers (`dark`, `flat`, `bias`/`offset`, `light`). Avec un appareil photo, rangez-les dans des dossiers portant ces noms.
2. **Empilement** : gardez « Qualité » et cliquez sur *Empiler*. L'onglet *Qualité des brutes* indique les images écartées et pourquoi.
3. **Traitement** : le traitement automatique est déjà appliqué. Ajustez ses curseurs et relancez-le, ou prenez les outils un par un. Molette : zoom. Double-clic : ajuster ou 100 %. Maj + glisser : recadrer.

Plusieurs filtres (L, R, V, B, Hα, OIII, SII) : mettez tout ensemble, chaque filtre est empilé à part et aligné sur les autres. Ensuite, *Image → Assembler des canaux*.

### Avec un Seestar (S30, S30 Pro, S50)

1. Dans l'application Seestar, activez l'enregistrement des images individuelles **avant** la séance.
2. Reliez le Seestar au PC en USB, puis copiez sur le PC le dossier de l'objet qui contient les fichiers `Light_….fit`.
3. Glissez ce dossier dans AstroStack. Les aperçus JPEG et l'empilement de l'appareil sont ignorés d'eux-mêmes. Ni dark ni flat à fournir.

Séparez les séances faites avec et sans le filtre LP. Le mode mosaïque n'est pas pris en charge.

## Contenu

- **Formats** : FITS, XISF, RAW (Canon, Nikon, Sony, Fuji, DNG…), TIFF, PNG, JPEG.
- **Empilement** : calibration, pixels chauds, dématriçage, alignement (rotation, retournement au méridien, distorsion optique), normalisation locale, pondération, rejets (sigma winsorisé, ESD, ajustement linéaire…), drizzle et Bayer drizzle.
- **Traitement** : gradient, couleurs, déconvolution, réduction du bruit (ondelettes, moyennes non locales), étirements (automatique, asinh, GHS, niveaux, courbes), contraste local, HDR, saturation, SCNR, étoiles (retrait, réduction), palettes RVB / SHO / HOO / LRVB, recettes réutilisables.

## Limites connues

- Pas d'IA : le retrait d'étoiles et la réduction du bruit n'atteignent pas StarXTerminator / NoiseXTerminator, surtout dans la Voie lactée.
- Couleurs calibrées sur la moyenne des étoiles du champ, sans catalogue (pas d'équivalent SPCC) ni résolution astrométrique.
- Pas de mosaïques, ni de vidéos planétaires.
- Capteurs X-Trans (Fuji) : dématriçage par LibRaw, sans Bayer drizzle.

## Développement

`python -m pytest astrostack/tests` compare les résultats à un ciel synthétique dont la vérité est connue. Le moteur est dans `kernels.py` (Numba), l'enchaînement dans `pipeline.py`, les outils dans `process.py` : un outil déclaré avec `@process` apparaît de lui-même dans l'interface.
