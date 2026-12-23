import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serveur as s


class TestPortail(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dossier = Path(tmp.name)
        for nom in ("copie/planetarium/index.html", "copie/planetarium/js/app.js",
                    "autre/index.html", "secret.txt", "perso.html"):
            f = self.dossier / nom
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("contenu " + nom)
        self.fichier = self.dossier / "reglages" / "config.json"
        self.portail = s.Portail(s.Config(self.fichier))
        s.HandlerPortail.portail = s.HandlerPages.portail = self.portail
        self.bases = []
        for h in (s.HandlerPortail, s.HandlerPages):
            srv = s.Serveur(("127.0.0.1", 0), h)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            self.bases.append(f"http://127.0.0.1:{srv.server_port}")
        s.detecter(self.portail.config, str(self.dossier))

    def http(self, url, corps=None, **entetes):
        data = None if corps is None else json.dumps(corps).encode()
        if data is not None:
            entetes = {"Content-Type": "application/json", **entetes}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, entetes)) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def api(self, nom, corps=None, jeton="", **entetes):
        code, r = self.http(f"{self.bases[0]}/api/{nom}", corps, **{"X-Jeton": jeton, **entetes})
        return code, json.loads(r)

    def admin(self):
        return self.api("mot-de-passe", {"nouveau": "orion-42"})[1]["jeton"]

    def noms(self, jeton=""):
        return [a["id"] for a in self.api("etat", jeton=jeton)[1]["apps"]]

    def test_detection_et_masquage(self):
        self.assertEqual(self.noms(), ["planetarium"])
        page = self.bases[1] + "/planetarium/index.html"
        self.assertEqual(self.http(page)[0], 200)
        self.assertEqual(self.http(self.bases[1] + "/planetarium/js/app.js")[0], 200)
        jeton = self.admin()
        self.api("visibilite", {"id": "planetarium", "visible": False}, jeton)
        self.assertEqual(self.noms(), [])
        self.assertEqual(len(self.noms(jeton)), len(s.CATALOGUE))
        self.assertEqual(self.api("lancer", {"id": "planetarium"})[0], 404)
        self.api("deconnexion", {}, jeton)
        self.assertEqual(self.http(page)[0], 404)
        # Le choix survit à un redémarrage et à une nouvelle recherche.
        config = s.Config(self.fichier)
        s.detecter(config, str(self.dossier))
        self.assertFalse(config.app("planetarium")["visible"])

    def test_commandes_reservees(self):
        for nom in ("visibilite", "deplacer", "enregistrer", "supprimer", "detecter", "parcourir"):
            self.assertEqual(self.api(nom, {"id": "planetarium"})[0], 401, nom)
        self.assertNotIn("emplacement", self.api("etat")[1]["apps"][0])

    def test_mot_de_passe(self):
        self.assertEqual(self.api("mot-de-passe", {"nouveau": "abc"})[0], 400)
        jeton = self.admin()
        self.assertEqual(self.api("mot-de-passe", {"nouveau": "pirate-1"})[0], 401)
        self.assertEqual(self.api("mot-de-passe", {"nouveau": "pirate-1", "actuel": "x"}, jeton)[0], 403)
        self.assertEqual(self.api("connexion", {"mot": "faux"})[0], 403)
        self.assertEqual(self.api("connexion", {"mot": "orion-42"})[0], 200)
        self.assertNotIn("orion-42", self.fichier.read_text("utf-8"))

    def test_requetes_etrangeres(self):
        self.assertEqual(self.api("lancer", {"id": "planetarium"}, Origin="http://mechant.example")[0], 403)
        self.assertEqual(self.api("lancer", {"id": "planetarium"}, **{"Content-Type": "text/plain"})[0], 403)
        for base in self.bases:
            self.assertEqual(self.http(base + "/", Host="mechant.example")[0], 403)

    def test_pas_de_sortie_du_dossier(self):
        for chemin in ("../../secret.txt", "..%2f..%2fsecret.txt", "%2e%2e/%2e%2e/secret.txt", "..%5c..%5csecret.txt", "js/"):
            self.assertEqual(self.http(f"{self.bases[1]}/planetarium/{chemin}")[0], 404, chemin)

    def test_ajout_ordre_suppression(self):
        jeton = self.admin()
        base = {"nom": "Perso", "categorie": "Préparer la nuit", "icone": "etoile"}
        for mauvais in ("", "javascript:alert(1)", "perso.html", str(self.dossier / "secret.txt")):
            self.assertEqual(self.api("enregistrer", {**base, "emplacement": mauvais}, jeton)[0], 400, mauvais)
        chemin = f'"{self.dossier / "perso.html"}"'  # guillemets de « Copier en tant que chemin »
        self.assertEqual(self.api("enregistrer", {**base, "emplacement": chemin}, jeton)[0], 200)
        ident = self.noms()[-1]
        self.assertEqual(self.noms(), ["planetarium", ident])
        self.api("deplacer", {"id": ident, "sens": "haut"}, jeton)
        self.assertEqual(self.noms(), [ident, "planetarium"])
        self.assertEqual(self.api("supprimer", {"id": "planetarium"}, jeton)[0], 400)
        self.assertEqual(self.api("supprimer", {"id": ident}, jeton)[0], 200)
        self.assertEqual(self.noms(), ["planetarium"])

    def test_nature(self):
        py = self.dossier / "a.py"
        py.write_text("import streamlit as st\n")
        self.assertEqual(s.nature(str(py)), "streamlit")
        py.write_text("print('streamlit')\n")
        self.assertEqual(s.nature(str(py)), "python")
        self.assertEqual(s.nature("https://example.org"), "lien")
        self.assertIsNone(s.nature(str(self.dossier / "absent.html")))

    @unittest.skipIf(os.name == "nt", "script shell")
    def test_lancement_programme(self):
        prog = self.dossier / "essai.sh"
        prog.write_text("#!/bin/sh\npwd > lance\n")
        prog.chmod(0o755)
        s.lancer({"emplacement": str(prog)})
        for _ in range(50):
            if (self.dossier / "lance").exists():
                break
            s.time.sleep(0.05)
        self.assertTrue((self.dossier / "lance").exists())


if __name__ == "__main__":
    unittest.main()
