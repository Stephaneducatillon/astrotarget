"""Applications astronomiques connues du portail.

« reperes » liste, par ordre de préférence, les fichiers qui permettent de
retrouver et de lancer chaque application (fin de chemin, jokers acceptés).
"""

PREPARER = "Préparer la nuit"
PHENOMENES = "Suivre les phénomènes"
IMAGES = "Traiter et mesurer"

CATALOGUE = [
    {"id": "nightscore", "nom": "NightScore Météo", "categorie": PREPARER, "icone": "lune",
     "description": "Note la nuit et choisit les cibles selon la météo, la Lune et la pollution lumineuse.",
     "reperes": ["nightscore_meteo.html", "nightscore.html"]},
    {"id": "astrotarget", "nom": "AstroTarget", "categorie": PREPARER, "icone": "cible",
     "description": "Planifie une observation à partir des catalogues Messier et NGC.",
     "reperes": ["astrotarget.py"]},
    {"id": "planetarium", "nom": "Planétarium", "categorie": PREPARER, "icone": "constellation",
     "description": "Le ciel vu de votre position : étoiles, constellations, planètes et objets Messier.",
     "reperes": ["planetarium/index.html"]},
    {"id": "transit-iss", "nom": "Transit ISS", "categorie": PHENOMENES, "icone": "transit",
     "description": "Quand et où voir l'ISS passer devant le Soleil ou la Lune.",
     "reperes": ["TransitISS/lancer.bat", "iss_transit/lancer.bat", "iss_transit/serveur.py"]},
    {"id": "cometes", "nom": "Comètes", "categorie": PHENOMENES, "icone": "comete",
     "description": "Diagramme d'observabilité d'une comète, nuit par nuit, pour un site donné.",
     "reperes": ["DiagrammeCometes.exe", "Lancer_Cometes.bat", "comete_app.py"]},
    {"id": "satellites", "nom": "CielScore Satellites", "categorie": PHENOMENES, "icone": "planete",
     "description": "Position des satellites autour d'une planète, passages, ombres et éclipses.",
     "reperes": ["cielscore_satellites/web/index.html", "cielscore_satellites/app.py"]},
    {"id": "astrovar", "nom": "AstroVar", "categorie": PHENOMENES, "icone": "courbe",
     "description": "Étoiles variables visibles, courbes de lumière et rapports AAVSO.",
     "reperes": ["AstroVar.exe", "AstroVar [0-9]*.exe", "variable_stars/www/index.html"]},
    {"id": "astrostack", "nom": "AstroStack", "categorie": IMAGES, "icone": "pile",
     "description": "Empile et traite les photos du ciel profond, y compris celles d'un Seestar.",
     "reperes": ["AstroStack.exe", "Lancer AstroStack.bat", "Lancer AstroStack.command"]},
    {"id": "lune", "nom": "Carte de ma Lune", "categorie": IMAGES, "icone": "crateres",
     "description": "Inscrit mers, cratères et sites de missions sur vos photos de la Lune.",
     "reperes": ["CarteDeMaLune.html", "lune/index.html"]},
    {"id": "photometrie", "nom": "FITS Photométrie", "categorie": IMAGES, "icone": "ouverture",
     "description": "Calibre une image FITS, détecte les étoiles et mesure leur éclat.",
     "reperes": ["fits_photometry.py"]},
]
