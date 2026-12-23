"""Portail Astro : lance et gère les applications d'astronomie de cet ordinateur.

Bibliothèque standard Python uniquement. Deux serveurs, accessibles depuis cet
ordinateur seulement :
  - http://127.0.0.1:8770 : la page du portail et ses commandes ;
  - http://127.0.0.1:8771 : les applications qui sont de simples pages HTML.
Les séparer empêche une application d'utiliser les commandes du portail.
"""
import fnmatch
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

from catalogue import CATALOGUE

PORT = 8770
PORT_PAGES = 8771
ICI = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
DONNEES = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "PortailAstro"
REPERES = {a["id"]: a["reperes"] for a in CATALOGUE}

PAGES = {".html", ".htm"}
PROGRAMMES = {".bat", ".cmd", ".exe", ".lnk"} if WINDOWS else {".command", ".sh", ".appimage", ".app"}
DOSSIERS_IGNORES = {"appdata", "node_modules", "site-packages", "__pycache__", "library",
                    "$recycle.bin", "windows", "venv"}
PROFONDEUR_MAX = 8
DUREE_RECHERCHE_MAX = 30


class Erreur(Exception):
    def __init__(self, message, code=400):
        super().__init__(message)
        self.code = code


# ─── Configuration ────────────────────────────────────────────────────────────

class Config:
    def __init__(self, chemin):
        self.chemin = Path(chemin)
        self.verrou = threading.RLock()
        self.nouvelle = not self.chemin.exists()
        self.data = {"mot_de_passe": None, "apps": []}
        if not self.nouvelle:
            self.data = json.loads(self.chemin.read_text("utf-8"))
        connues = {a["id"] for a in self.data["apps"]}
        for modele in CATALOGUE:
            if modele["id"] not in connues:
                app = {k: v for k, v in modele.items() if k != "reperes"}
                self.data["apps"].append({**app, "emplacement": "", "visible": True})

    def enregistrer(self):
        with self.verrou:
            self.chemin.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.chemin.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), "utf-8")
            os.replace(tmp, self.chemin)

    def app(self, ident):
        for app in self.data["apps"]:
            if app["id"] == ident:
                return app
        raise Erreur("Application inconnue.", 404)


def nature(emplacement):
    """Façon d'ouvrir un emplacement, ou None s'il est absent ou non pris en charge."""
    if not emplacement:
        return None
    if re.match(r"https?://", emplacement, re.I):
        return "lien"
    chemin = Path(emplacement)
    if not (chemin.is_absolute() and chemin.exists()):
        return None
    suffixe = chemin.suffix.lower()
    if suffixe in PAGES:
        return "page"
    if suffixe in PROGRAMMES:
        return "programme"
    if suffixe == ".py":
        try:
            texte = chemin.read_text("utf-8", "replace")
        except OSError:
            return None
        return "streamlit" if re.search(r"^\s*(import|from) streamlit\b", texte, re.M) else "python"
    return None


def vue(app, admin):
    genre = nature(app["emplacement"])
    resultat = {k: app[k] for k in ("id", "nom", "description", "categorie", "icone")}
    resultat["nature"] = genre
    if genre == "lien":
        resultat["url"] = app["emplacement"]
    elif genre == "page":
        resultat["url"] = (f"http://127.0.0.1:{PORT_PAGES}/{app['id']}/"
                           + quote(Path(app["emplacement"]).name))
    if admin:
        resultat.update(emplacement=app["emplacement"], visible=app["visible"],
                        integree=app["id"] in REPERES)
    return resultat


# ─── Recherche des applications sur le disque ─────────────────────────────────

def chercher(racines, duree_max=DUREE_RECHERCHE_MAX):
    """Renvoie ({id: chemin}, recherche terminée ?)."""
    motifs = []
    for ident, reperes in REPERES.items():
        for rang, repere in enumerate(reperes):
            suffixe = Path(repere).suffix.lower()
            if suffixe in PAGES | PROGRAMMES | {".py"}:
                motifs.append((ident, rang, repere.lower()))
    fin = time.monotonic() + duree_max
    trouves = {}  # id -> (rang, -date, chemin) : le meilleur repère, puis la copie la plus récente
    vus = set()
    for racine in racines:
        pile = [(str(racine), 0)]
        while pile:
            if time.monotonic() > fin:
                return {i: t[2] for i, t in trouves.items()}, False
            dossier, niveau = pile.pop()
            if dossier in vus:
                continue
            vus.add(dossier)
            try:
                entrees = list(os.scandir(dossier))
            except OSError:
                continue
            for e in entrees:
                nom = e.name.lower()
                try:
                    if e.is_dir(follow_symlinks=False):
                        if niveau < PROFONDEUR_MAX and nom[0] != "." and nom not in DOSSIERS_IGNORES:
                            pile.append((e.path, niveau + 1))
                        continue
                    chemin = "/" + e.path.lower().replace("\\", "/")
                    for ident, rang, motif in motifs:
                        if (fnmatch.fnmatchcase(nom, motif.rsplit("/", 1)[-1])
                                and fnmatch.fnmatchcase(chemin, "*/" + motif)):
                            candidat = (rang, -e.stat().st_mtime, e.path)
                            if ident not in trouves or candidat < trouves[ident]:
                                trouves[ident] = candidat
                except OSError:
                    continue
    return {i: t[2] for i, t in trouves.items()}, True


def racines_par_defaut():
    racines = []
    local = os.environ.get("LOCALAPPDATA")
    if local:
        racines += [Path(local) / "TransitISS", Path(local) / "Programs"]
    return racines + [ICI.parent, Path.home()]


def detecter(config, dossier=""):
    dossier = dossier.strip().strip('"')
    if dossier and not Path(dossier).is_dir():
        raise Erreur("Ce dossier n'existe pas.")
    trouves, complet = chercher([Path(dossier)] if dossier else racines_par_defaut())
    ajoutees = []
    with config.verrou:
        for ident, chemin in trouves.items():
            app = config.app(ident)
            if nature(app["emplacement"]) is None:  # ne remplace jamais un emplacement valide
                app["emplacement"] = chemin
                ajoutees.append(app["nom"])
        config.enregistrer()
    return {"ajoutees": ajoutees, "complet": complet}


# ─── Lancement ────────────────────────────────────────────────────────────────

def port_ouvert(port):
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def port_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def demarrer(commande, dossier):
    options = {"cwd": str(dossier)}
    if WINDOWS:
        options["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    else:
        options["start_new_session"] = True
    return subprocess.Popen(commande, **options)


def python_pour(dossier):
    """Python de l'environnement virtuel voisin s'il existe, sinon celui du portail."""
    for nom in (".venv", "venv"):
        exe = dossier / nom / ("Scripts/python.exe" if WINDOWS else "bin/python")
        if exe.exists():
            return str(exe)
    return sys.executable


_streamlit = {}  # chemin -> (processus, port)
_verrou_lancement = threading.Lock()


def lancer_streamlit(chemin):
    url = "http://127.0.0.1:{}"
    with _verrou_lancement:
        processus, port = _streamlit.get(str(chemin), (None, None))
        if processus and processus.poll() is None:
            if port_ouvert(port):
                webbrowser.open(url.format(port))
            return "Déjà lancée."
        python = python_pour(chemin.parent)
        if subprocess.run([python, "-c", "import streamlit"], capture_output=True).returncode:
            besoins = chemin.parent / "requirements.txt"
            cible = f'-r "{besoins}"' if besoins.exists() else "streamlit"
            raise Erreur("Il manque des modules Python. Dans une invite de commandes, tapez : "
                         f'"{python}" -m pip install {cible}')
        port = port_libre()
        processus = demarrer(
            [python, "-m", "streamlit", "run", str(chemin), "--server.port", str(port),
             "--server.address", "127.0.0.1", "--server.headless", "true",
             "--browser.gatherUsageStats", "false"], chemin.parent)
        _streamlit[str(chemin)] = (processus, port)

    def ouvrir_quand_pret():
        for _ in range(240):
            if processus.poll() is not None:
                return
            if port_ouvert(port):
                webbrowser.open(url.format(port))
                return
            time.sleep(0.5)
    threading.Thread(target=ouvrir_quand_pret, daemon=True).start()
    return "Démarrage en cours : l'onglet s'ouvrira dans quelques secondes."


def lancer(app):
    genre = nature(app["emplacement"])
    chemin = Path(app["emplacement"])
    try:
        if genre == "streamlit":
            return lancer_streamlit(chemin)
        if genre == "python":
            demarrer([python_pour(chemin.parent), str(chemin)], chemin.parent)
        elif genre == "programme":
            if WINDOWS:
                os.startfile(str(chemin), "open", "", str(chemin.parent))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(chemin)], cwd=str(chemin.parent))
            else:
                demarrer([str(chemin)], chemin.parent)
        else:
            raise Erreur("Fichier introuvable. Corrigez son emplacement dans l'administration.")
    except OSError as e:
        raise Erreur(f"Le lancement a échoué : {e.strerror or e}")
    return "Lancement en cours."


def choisir_fichier():
    """Ouvre la fenêtre « Ouvrir un fichier » du système (dans un processus à part)."""
    code = ("import sys, tkinter as tk; from tkinter import filedialog as f; r = tk.Tk(); r.withdraw(); "
            "r.attributes('-topmost', True); "
            "sys.stdout.buffer.write((f.askopenfilename(parent=r, title='Choisir une application') or '').encode())")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True)
    if r.returncode:
        raise Erreur("La fenêtre de sélection n'est pas disponible. Collez le chemin du fichier.")
    chemin = r.stdout.decode("utf-8")
    return str(Path(chemin)) if chemin else ""


# ─── Administration ───────────────────────────────────────────────────────────

def hacher(mot, sel):
    return hashlib.pbkdf2_hmac("sha256", mot.encode("utf-8"), bytes.fromhex(sel), 300_000).hex()


class Portail:
    """État et commandes, indépendants du protocole HTTP."""

    def __init__(self, config):
        self.config = config
        self.sessions = set()
        self.verrou_connexion = threading.Lock()

    def verifier(self, mot):
        # Un essai à la fois, ralenti en cas d'erreur : freine les essais en série.
        with self.verrou_connexion:
            enregistre = self.config.data["mot_de_passe"]
            if enregistre and hmac.compare_digest(hacher(mot, enregistre["sel"]), enregistre["hash"]):
                return
            time.sleep(0.7)
            raise Erreur("Mot de passe incorrect.", 403)

    def ouvrir_session(self):
        jeton = secrets.token_urlsafe(32)
        self.sessions.add(jeton)
        return {"jeton": jeton}

    def etat(self, admin):
        with self.config.verrou:
            apps = [vue(a, admin) for a in self.config.data["apps"] if admin or a["visible"]]
            return {"admin": admin, "protege": bool(self.config.data["mot_de_passe"]),
                    "apps": [a for a in apps if admin or a["nature"]]}

    def commande(self, nom, corps, jeton):
        admin = jeton in self.sessions
        if nom == "connexion":
            self.verifier(texte(corps, "mot"))
            return self.ouvrir_session()
        if nom == "mot-de-passe":
            return self.changer_mot_de_passe(corps, admin)
        if nom == "lancer":
            app = self.config.app(texte(corps, "id"))
            if not (app["visible"] or admin):
                raise Erreur("Application inconnue.", 404)
            return {"message": lancer(app)}
        if not admin:
            raise Erreur("Session d'administration expirée. Reconnectez-vous.", 401)
        if nom == "deconnexion":
            self.sessions.discard(jeton)
            return {}
        if nom == "detecter":
            return detecter(self.config, texte(corps, "dossier"))
        if nom == "parcourir":
            return {"chemin": choisir_fichier()}
        with self.config.verrou:
            if nom == "visibilite":
                self.config.app(texte(corps, "id"))["visible"] = corps.get("visible") is True
            elif nom == "deplacer":
                self.deplacer(texte(corps, "id"), corps.get("sens"))
            elif nom == "enregistrer":
                self.enregistrer_app(corps)
            elif nom == "supprimer":
                app = self.config.app(texte(corps, "id"))
                if app["id"] in REPERES:
                    raise Erreur("Cette application fait partie du portail : masquez-la.")
                self.config.data["apps"].remove(app)
            else:
                raise Erreur("Commande inconnue.", 404)
            self.config.enregistrer()
        return {}

    def changer_mot_de_passe(self, corps, admin):
        nouveau = texte(corps, "nouveau")
        if len(nouveau) < 6:
            raise Erreur("Choisissez au moins 6 caractères.")
        with self.config.verrou:
            if self.config.data["mot_de_passe"]:
                if not admin:
                    raise Erreur("Session d'administration expirée. Reconnectez-vous.", 401)
                self.verifier(texte(corps, "actuel"))
            sel = secrets.token_hex(16)
            self.config.data["mot_de_passe"] = {"sel": sel, "hash": hacher(nouveau, sel)}
            self.config.enregistrer()
        self.sessions.clear()
        return self.ouvrir_session()

    def deplacer(self, ident, sens):
        """Échange l'application avec sa voisine de la même catégorie."""
        apps = self.config.data["apps"]
        app = self.config.app(ident)
        groupe = [i for i, a in enumerate(apps) if a["categorie"] == app["categorie"]]
        rang = groupe.index(apps.index(app))
        voisin = rang + (-1 if sens == "haut" else 1)
        if 0 <= voisin < len(groupe):
            i, j = groupe[rang], groupe[voisin]
            apps[i], apps[j] = apps[j], apps[i]

    def enregistrer_app(self, corps):
        champs = {k: texte(corps, k).strip() for k in ("nom", "description", "categorie", "icone")}
        champs["emplacement"] = texte(corps, "emplacement").strip().strip('"')
        if not champs["nom"]:
            raise Erreur("Donnez un nom à l'application.")
        champs["categorie"] = champs["categorie"] or "Autres"
        ident = texte(corps, "id")
        app = self.config.app(ident) if ident else None
        # L'emplacement d'une application fournie peut rester vide tant qu'elle n'est pas installée.
        if (champs["emplacement"] or not app) and not nature(champs["emplacement"]):
            raise Erreur("Emplacement introuvable ou non pris en charge. Indiquez une adresse "
                         "http(s) ou un fichier : page .html, script .py ou programme "
                         f"({', '.join(sorted(PROGRAMMES))}).")
        if app:
            app.update(champs)
        else:
            self.config.data["apps"].append(
                {"id": "app-" + secrets.token_hex(4), **champs, "visible": True})


def texte(corps, cle):
    valeur = corps.get(cle, "")
    if not isinstance(valeur, str) or len(valeur) > 1000:
        raise Erreur("Demande invalide.")
    return valeur


# ─── Serveurs HTTP ────────────────────────────────────────────────────────────

class Commun:
    portail = None

    def hote_valide(self):
        # Refuse les autres noms d'hôte (protection contre le « DNS rebinding »).
        hote = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return hote in ("127.0.0.1", "localhost")

    def log_message(self, *args):
        pass


class HandlerPortail(Commun, BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.hote_valide():
            return self.send_error(403)
        chemin = urlparse(self.path).path
        if chemin == "/":
            return self.repondre(200, (ICI / "index.html").read_bytes(), "text/html; charset=utf-8")
        if chemin == "/api/ping":
            return self.json(200, {"app": "portail-astro"})
        if chemin == "/api/etat":
            admin = self.headers.get("X-Jeton", "") in self.portail.sessions
            return self.json(200, self.portail.etat(admin))
        self.send_error(404)

    def do_POST(self):
        # Un autre site ne peut pas envoyer de JSON ici sans l'accord du portail, jamais donné.
        origine = self.headers.get("Origin")
        if (not self.hote_valide()
                or origine not in (None, f"http://{self.headers.get('Host')}")
                or self.headers.get("Content-Type") != "application/json"):
            return self.json(403, {"erreur": "Demande refusée."})
        try:
            taille = int(self.headers.get("Content-Length") or 0)
            if not 0 <= taille <= 20_000:
                raise Erreur("Demande trop longue.")
            try:
                corps = json.loads(self.rfile.read(taille))
            except ValueError:
                raise Erreur("Demande invalide.")
            if not isinstance(corps, dict):
                raise Erreur("Demande invalide.")
            nom = urlparse(self.path).path.removeprefix("/api/")
            self.json(200, self.portail.commande(nom, corps, self.headers.get("X-Jeton", "")))
        except Erreur as e:
            self.json(e.code, {"erreur": str(e)})
        except OSError as e:
            self.json(500, {"erreur": f"Enregistrement impossible : {e.strerror or e}"})

    def json(self, code, data):
        self.repondre(code, json.dumps(data).encode("utf-8"), "application/json")

    def repondre(self, code, corps, genre):
        self.send_response(code)
        self.send_header("Content-Type", genre)
        self.send_header("Content-Length", str(len(corps)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(corps)


class HandlerPages(Commun, SimpleHTTPRequestHandler):
    """Sert /<id>/… depuis le dossier de l'application correspondante."""
    # Types fixés ici : le registre Windows associe parfois .js à text/plain.
    extensions_map = {
        "": "application/octet-stream", ".html": "text/html; charset=utf-8",
        ".htm": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".json": "application/json", ".webmanifest": "application/manifest+json",
        ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon",
        ".webp": "image/webp", ".woff2": "font/woff2", ".wasm": "application/wasm",
        ".pdf": "application/pdf", ".txt": "text/plain; charset=utf-8",
    }

    def send_head(self):
        if not self.hote_valide():
            return self.send_error(403)
        ident, _, self.reste = unquote(urlparse(self.path).path).lstrip("/").partition("/")
        try:
            app = self.portail.config.app(ident)
        except Erreur:
            return self.send_error(404)
        if nature(app["emplacement"]) != "page" or not (app["visible"] or self.portail.sessions):
            return self.send_error(404)
        self.directory = str(Path(app["emplacement"]).parent)
        return super().send_head()

    def translate_path(self, path):
        return super().translate_path("/" + quote(self.reste))

    def list_directory(self, path):
        self.send_error(404)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


class Serveur(ThreadingHTTPServer):
    daemon_threads = True
    # Sous Windows, SO_REUSEADDR laisserait deux serveurs partager le même port.
    allow_reuse_address = not WINDOWS


def deja_lance(url):
    try:
        ouvreur = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with ouvreur.open(url + "/api/ping", timeout=2) as r:
            return json.load(r).get("app") == "portail-astro"
    except (OSError, ValueError):
        return False


def main():
    navigateur = "--sans-navigateur" not in sys.argv
    url = f"http://127.0.0.1:{PORT}"
    fichier = DONNEES / "config.json"
    try:
        config = Config(fichier)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"Réglages illisibles ({e}). Corrigez ou supprimez {fichier}, puis relancez.")
        return 1

    if "--oublier-mot-de-passe" in sys.argv:
        if deja_lance(url):
            print("Fermez d'abord la fenêtre du portail, puis recommencez.")
            return 1
        config.data["mot_de_passe"] = None
        config.enregistrer()
        print("Mot de passe effacé : le portail en demandera un nouveau.")
        return 0

    portail = Portail(config)
    HandlerPortail.portail = HandlerPages.portail = portail
    try:
        serveur = Serveur(("127.0.0.1", PORT), HandlerPortail)
        pages = Serveur(("127.0.0.1", PORT_PAGES), HandlerPages)
    except OSError:
        if deja_lance(url):
            print("Le portail est déjà lancé : ouverture du navigateur.")
            if navigateur:
                webbrowser.open(url)
            return 0
        print(f"Le port {PORT} ou {PORT_PAGES} est utilisé par un autre programme. "
              "Fermez-le puis réessayez.")
        return 1

    if config.nouvelle:
        print("Premier lancement : recherche de vos applications (30 secondes au plus)…", flush=True)
        trouvees = detecter(config)["ajoutees"]
        print(f"{len(trouvees)} trouvée(s) : {', '.join(trouvees) or 'aucune'}")
    threading.Thread(target=pages.serve_forever, daemon=True).start()
    print(f"Portail Astro est lancé : {url}\nFermez cette fenêtre pour l'arrêter.", flush=True)
    if navigateur:
        webbrowser.open(url)
    try:
        serveur.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
