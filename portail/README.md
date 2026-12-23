# Portail Astro

Une page qui réunit les applications d'astronomie installées sur l'ordinateur et les ouvre d'un clic.
Un mode administrateur choisit celles qui sont visibles ou masquées.

## Lancer (Windows)

Double-cliquez sur `lancer.bat` ([Python](https://www.python.org/downloads/) 3.10 ou plus récent requis,
aucun module à installer). La page s'ouvre sur http://127.0.0.1:8770. Gardez la fenêtre noire ouverte :
la fermer arrête le portail. Sur macOS et Linux : `python3 serveur.py`.

Au premier lancement, le portail cherche les applications dans votre dossier personnel. Celles qu'il ne
trouve pas restent signalées dans l'administration.

`index.html` ouvert seul ne suffit pas : un navigateur n'a pas le droit de démarrer un programme.

## Administrer

Bouton **Administration**. Le mot de passe se choisit à la première ouverture. On peut ensuite :

- afficher ou masquer chaque application, et changer l'ordre ;
- modifier son nom, sa description, sa rubrique, son illustration et son emplacement ;
- ajouter une application : page `.html`, programme, script `.py` (Streamlit compris) ou adresse web ;
- relancer la recherche, par exemple dans un dossier d'un autre disque.

Mot de passe oublié : fermez le portail, puis `python serveur.py --oublier-mot-de-passe`.

Le mot de passe protège les réglages du portail. Il n'empêche pas d'ouvrir une application masquée
directement depuis son dossier.

## Bon à savoir

- Les réglages sont dans `%LOCALAPPDATA%\PortailAstro\config.json`.
- Le portail n'est accessible que depuis cet ordinateur.
- Une page HTML ouverte par le portail ne retrouve pas les préférences enregistrées quand vous
  l'ouvriez par double-clic : le navigateur les range séparément.
- Pour qu'une nouvelle application soit reconnue automatiquement, ajoutez-la dans `catalogue.py`.

Tests : `python -m unittest discover tests`
