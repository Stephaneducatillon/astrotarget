"""Serveur local de Transit ISS (bibliothèque standard Python uniquement).

Il sert l'interface sur http://127.0.0.1:8765 et télécharge les éléments
orbitaux (TLE), gardés en cache pour rester utilisables hors connexion.
"""
import json
import os
import re
import sys
import threading
import time
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

VERSION = "1.0"
PORT = 8765
WEB = Path(__file__).resolve().parent / "web"
CACHE = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "TransitISS-donnees"
CACHE_MAX_AGE = 3 * 3600  # CelesTrak demande de ne pas l'interroger plus souvent
RETRY_DELAY = 300         # après un échec, délai avant de réessayer
SOURCES = [
    ("CelesTrak", "https://celestrak.org/NORAD/elements/gp.php?CATNR={}&FORMAT=TLE"),
    ("tle.ivanstanojevic.me", "https://tle.ivanstanojevic.me/api/tle/{}"),
]
_lock = threading.Lock()
_last_failure = {}


def checksum_ok(line):
    total = sum(int(c) if c.isdigit() else c == "-" for c in line[:68])
    return len(line) >= 69 and line[68].isdigit() and total % 10 == int(line[68])


def parse_tle(text, norad):
    """Extrait un TLE valide d'une réponse texte ou JSON, sinon lève ValueError."""
    if text.lstrip().startswith("{"):
        data = json.loads(text)
        lines = [data.get("name", ""), data.get("line1", ""), data.get("line2", "")]
    else:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
    l1 = next((l for l in lines if l.startswith("1 ")), "")
    l2 = next((l for l in lines if l.startswith("2 ")), "")
    if not (checksum_ok(l1) and checksum_ok(l2)):
        raise ValueError("réponse sans TLE valide")
    if l1[2:7].strip().lstrip("0") != str(norad) or l2[2:7].strip().lstrip("0") != str(norad):
        raise ValueError("TLE d'un autre satellite")
    name = lines[0] if not lines[0].startswith("1 ") else f"NORAD {norad}"
    return {"name": name.removeprefix("0 "), "line1": l1, "line2": l2}


def get_tle(norad, force=False):
    path = CACHE / f"{norad}.json"
    with _lock:
        cached = None
        try:
            cached = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            pass
        age = time.time() - cached["fetched"] if cached else None
        # Même en actualisation forcée, on respecte un minimum de 10 minutes.
        if cached and age < (600 if force else CACHE_MAX_AGE):
            return {**cached, "stale": False}
        errors = ["dernier essai il y a moins de 5 minutes"]
        if force or time.time() - _last_failure.get(norad, 0) > RETRY_DELAY:
            errors = []
            for source, url in SOURCES:
                try:
                    req = urllib.request.Request(
                        url.format(norad), headers={"User-Agent": f"TransitISS/{VERSION}"})
                    with urllib.request.urlopen(req, timeout=12) as r:
                        tle = parse_tle(r.read(20000).decode("utf-8", "replace"), norad)
                    tle.update(norad=norad, source=source, fetched=time.time())
                    CACHE.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(tle), "utf-8")
                    _last_failure.pop(norad, None)
                    return {**tle, "stale": False}
                except Exception as e:  # réseau, HTTP ou contenu : on passe à la source suivante
                    errors.append(f"{source} : {e}")
            _last_failure[norad] = time.time()
        if cached:
            return {**cached, "stale": True}
        raise RuntimeError(" ; ".join(errors))


class Handler(SimpleHTTPRequestHandler):
    # Types fixés ici : le registre Windows associe parfois .js à text/plain.
    extensions_map = {
        "": "application/octet-stream", ".html": "text/html; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".png": "image/png", ".ico": "image/x-icon", ".json": "application/json",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_GET(self):
        # Refuse les autres noms d'hôte (protection contre le « DNS rebinding »).
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost"):
            return self.send_error(403)
        url = urlparse(self.path)
        if url.path == "/api/ping":
            return self.reply(200, {"app": "transit-iss", "version": VERSION})
        if url.path == "/api/tle":
            q = parse_qs(url.query)
            norad = q.get("norad", [""])[0]
            if not re.fullmatch(r"[1-9]\d{0,4}", norad):
                return self.reply(400, {"error": "Numéro NORAD invalide (1 à 5 chiffres)"})
            try:
                return self.reply(200, get_tle(int(norad), q.get("force") == ["1"]))
            except RuntimeError as e:
                return self.reply(502, {"error": str(e)})
        super().do_GET()

    def reply(self, code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # Sous Windows, SO_REUSEADDR laisserait deux serveurs partager le même port.
    allow_reuse_address = os.name != "nt"


def already_running(url):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/api/ping", timeout=2) as r:
            return json.load(r).get("app") == "transit-iss"
    except (OSError, ValueError):
        return False


def main():
    browser = "--sans-navigateur" not in sys.argv
    url = f"http://127.0.0.1:{PORT}"
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        if already_running(url):
            print("Transit ISS est déjà lancé : ouverture du navigateur.")
            if browser:
                webbrowser.open(url)
            return 0
        print(f"Le port {PORT} est utilisé par un autre programme. Fermez-le puis réessayez.")
        return 1
    print(f"Transit ISS est lancé : {url}\nFermez cette fenêtre pour arrêter l'application.", flush=True)
    if browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
