"""Fenêtre principale (tkinter)."""
from __future__ import annotations

import queue
import re
import threading
import time
import tkinter as tk
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from . import __version__, jpl, lieux, stockage, tables
from .calcul import Site, calculer, datetime_de_jd
from .graphique import FOND, lecture, tracer

GRIS, PANNEAU, CLAIR, DOUX = "#0b1020", "#111a30", "#e2e8f0", "#94a3b8"


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"Diagramme d'observabilité des comètes {__version__}")
        # Les polices suivent la densité de l'écran, les tailles en pixels non.
        self.echelle = max(1.0, self.winfo_fpixels("1i") / 96)
        L = min(self._px(1500), self.winfo_screenwidth())
        H = min(self._px(960), self.winfo_screenheight() - self._px(80))
        self.geometry(f"{L}x{max(H, 600)}")
        self.minsize(min(L, self._px(1000)), min(H, self._px(640)))
        self.configure(bg=GRIS)
        self.file = queue.Queue()
        self.cometes, self.affichees, self.sites = [], [], []
        self.comete = self.res = self.fig = None
        self.occupe = 0
        self.reglages = stockage.lire("reglages.json", {})
        self._style()
        self._construire()
        self.protocol("WM_DELETE_WINDOW", self._quitter)
        self._relever()
        self.actualiser_catalogue()

    def _px(self, n):
        return round(n * self.echelle)

    # ── Construction ────────────────────────────────────────────────────────
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=PANNEAU, foreground=CLAIR, fieldbackground=GRIS,
                    bordercolor="#24324d", lightcolor=PANNEAU, darkcolor=PANNEAU,
                    font=("Segoe UI", 10))
        s.configure("Doux.TLabel", foreground=DOUX, font=("Segoe UI", 9))
        s.configure("Titre.TLabel", font=("Segoe UI", 10, "bold"))
        s.configure("TButton", padding=5, background="#1e2b49")
        s.map("TButton", background=[("disabled", PANNEAU), ("active", "#2b3d66")],
              foreground=[("disabled", "#5b6b86")])
        s.configure("Tracer.TButton", background="#1d4ed8", font=("Segoe UI", 11, "bold"))
        s.map("Tracer.TButton", background=[("disabled", "#1e2b49"), ("active", "#2563eb")])
        s.configure("Treeview", background=GRIS, fieldbackground=GRIS, rowheight=self._px(23))
        s.configure("Treeview.Heading", background="#1e2b49")
        s.configure("TScrollbar", background="#33456b", troughcolor=GRIS, arrowcolor=CLAIR)
        s.map("TScrollbar", background=[("disabled", PANNEAU), ("active", "#45598a")])
        s.map("Treeview", background=[("selected", "#1d4ed8")])
        s.map("TCombobox", fieldbackground=[("readonly", GRIS)], foreground=[("readonly", CLAIR)])
        s.configure("TNotebook.Tab", padding=(12, 5), background=PANNEAU)
        s.map("TNotebook.Tab", background=[("selected", "#1e2b49")])
        self.option_add("*TCombobox*Listbox.background", GRIS)
        self.option_add("*TCombobox*Listbox.foreground", CLAIR)

    def _construire(self):
        r = self.reglages
        self.etat = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.etat, anchor="w", padding=(10, 5)).pack(
            side="bottom", fill="x")
        g = ttk.Frame(self, padding=12, width=self._px(375))
        g.pack(side="left", fill="y")
        g.pack_propagate(False)

        # Bas du panneau d'abord : les boutons restent visibles sur un petit écran.
        bas = ttk.Frame(g)
        bas.pack(side="bottom", fill="x")
        self.b_tracer = ttk.Button(bas, text="Tracer le diagramme", style="Tracer.TButton",
                                   command=self.tracer)
        self.b_tracer.pack(fill="x", pady=(10, 4))
        self.b_image = ttk.Button(bas, text="Enregistrer l'image…", command=self.exporter_image,
                                  state="disabled")
        self.b_image.pack(fill="x", pady=2)
        self.b_csv = ttk.Button(bas, text="Exporter les tableaux (CSV)…",
                                command=self.exporter_csv, state="disabled")
        self.b_csv.pack(fill="x", pady=2)

        cadre_obs = ttk.Frame(g)
        cadre_obs.pack(side="bottom", fill="x")
        ttk.Label(cadre_obs, text="Observatoire et logo (facultatif)", style="Titre.TLabel").pack(
            anchor="w", pady=(10, 3))
        l = ttk.Frame(cadre_obs)
        l.pack(fill="x")
        self.v_obs = tk.StringVar(value=r.get("observatoire", ""))
        ttk.Entry(l, textvariable=self.v_obs).pack(side="left", fill="x", expand=True)
        self.logo = r.get("logo", "")
        self.b_logo = ttk.Button(l, command=self._choisir_logo, width=12)
        self.b_logo.pack(side="left", padx=(6, 0))
        self._maj_logo()

        cadre_dates = ttk.Frame(g)
        cadre_dates.pack(side="bottom", fill="x")
        ttk.Label(cadre_dates, text="Période (AAAA-MM-JJ)", style="Titre.TLabel").pack(
            anchor="w", pady=(10, 3))
        l = ttk.Frame(cadre_dates)
        l.pack(fill="x")
        self.v_debut = tk.StringVar(value=date.today().isoformat())
        self.v_fin = tk.StringVar(value=(date.today() + timedelta(days=120)).isoformat())
        ttk.Entry(l, textvariable=self.v_debut, width=12).pack(side="left")
        ttk.Label(l, text="  au  ").pack(side="left")
        ttk.Entry(l, textvariable=self.v_fin, width=12).pack(side="left")

        cadre_site = ttk.Frame(g)
        cadre_site.pack(side="bottom", fill="x")
        ttk.Label(cadre_site, text="Site d'observation", style="Titre.TLabel").pack(
            anchor="w", pady=(10, 3))
        l = ttk.Frame(cadre_site)
        l.pack(fill="x")
        self.v_site = tk.StringVar(value=r.get("site_saisi", "Prisches"))
        e = ttk.Entry(l, textvariable=self.v_site)
        e.pack(side="left", fill="x", expand=True)
        e.bind("<Return>", lambda _: self.chercher_site())
        ttk.Button(l, text="Chercher", command=self.chercher_site, width=12).pack(
            side="left", padx=(6, 0))
        self.c_site = ttk.Combobox(cadre_site, state="readonly")
        self.c_site.pack(fill="x", pady=(5, 0))
        self.site_cherche = None
        if r.get("site"):
            self._poser_sites([Site(**r["site"])], self.v_site.get())

        ttk.Label(g, text="Comète", style="Titre.TLabel").pack(anchor="w", pady=(0, 3))
        self.v_rech = tk.StringVar()
        ttk.Entry(g, textvariable=self.v_rech).pack(fill="x")
        self.v_rech.trace_add("write", lambda *_: self._remplir())
        ttk.Label(g, text="Nom ou désignation. Vide : comètes du moment.",
                  style="Doux.TLabel").pack(anchor="w")
        l = ttk.Frame(g)
        l.pack(fill="x", pady=4)
        ttk.Label(l, text="Magnitude limite").pack(side="left")
        self.v_mag = tk.StringVar(value=str(r.get("mag_limite", 17)))
        sp = ttk.Spinbox(l, from_=4, to=20, textvariable=self.v_mag, width=5)
        sp.pack(side="left", padx=6)
        self.v_mag.trace_add("write", lambda *_: self._remplir())
        ttk.Button(l, text="Actualiser JPL",
                   command=lambda: self.actualiser_catalogue(True)).pack(side="right")
        self.l_maj = ttk.Label(g, style="Doux.TLabel", text="")
        self.l_maj.pack(anchor="w")
        l = ttk.Frame(g)                          # au-dessus des autres cadres du bas
        l.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Label(l, text="Magnitude :  M1").pack(side="left")
        self.v_m1, self.v_k1 = tk.StringVar(), tk.StringVar()
        ttk.Entry(l, textvariable=self.v_m1, width=6).pack(side="left", padx=(5, 10))
        ttk.Label(l, text="K1").pack(side="left")
        ttk.Entry(l, textvariable=self.v_k1, width=6).pack(side="left", padx=5)
        ttk.Label(l, text="modifiables", style="Doux.TLabel").pack(side="left")
        self.liste = self._tableau(g, ("Comète", "Mag.", "Périhélie"), (180, 45, 95))
        self.liste.bind("<<TreeviewSelect>>", self._choix_comete)
        self.liste.bind("<Double-1>", lambda _: self.tracer())

        self.onglets = ttk.Notebook(self)
        self.onglets.pack(side="right", fill="both", expand=True)
        self.zone = tk.Frame(self.onglets, bg=FOND)
        self.onglets.add(self.zone, text="Diagramme")
        self.canevas = None
        self.t_pass = self._onglet("Instants d'iso-hauteur", tables.COLONNES_PASSAGES)
        self.t_eph = self._onglet("Éphéméride", tables.COLONNES_EPHEM)
        self.t_hist = self._onglet("Éléments orbitaux", (
            "Source", "Époque", "q (ua)", "e", "i (°)", "Nœud (°)", "Arg. péri. (°)",
            "Périhélie", "M1", "K1"))

    def _tableau(self, parent, colonnes, largeurs=None):
        f = ttk.Frame(parent)
        f.pack(fill="both", expand=True)
        t = ttk.Treeview(f, columns=colonnes, show="headings", height=6)
        d = ttk.Scrollbar(f, command=t.yview)
        t.configure(yscrollcommand=d.set)
        d.pack(side="right", fill="y")
        if not largeurs:
            h = ttk.Scrollbar(f, orient="horizontal", command=t.xview)
            t.configure(xscrollcommand=h.set)
            h.pack(side="bottom", fill="x")
        t.pack(side="left", fill="both", expand=True)
        for k, c in enumerate(colonnes):
            t.heading(c, text=c)
            t.column(c, width=self._px(largeurs[k] if largeurs else 110), minwidth=40,
                     anchor="w" if largeurs and k == 0 else "center")
        return t

    def _onglet(self, titre, colonnes):
        f = ttk.Frame(self.onglets)
        self.onglets.add(f, text=titre)
        return self._tableau(f, colonnes)

    # ── Tâches de fond ──────────────────────────────────────────────────────
    def _lancer(self, message, travail, suite):
        """Exécute travail() hors du fil graphique puis suite(résultat)."""
        self.occupe += 1
        self.etat.set(message)
        self.b_tracer.configure(state="disabled")

        def fil():
            try:
                self.file.put((suite, travail(), None))
            except Exception as exc:              # rapporté à l'utilisateur
                self.file.put((suite, None, exc))
        threading.Thread(target=fil, daemon=True).start()

    def _relever(self):
        try:
            while True:
                suite, valeur, erreur = self.file.get_nowait()
                self.occupe -= 1
                if not self.occupe:
                    self.b_tracer.configure(state="normal")
                if erreur is None:
                    suite(valeur)
                else:
                    self.etat.set(str(erreur))
                    messagebox.showerror("Comètes", str(erreur), parent=self)
        except queue.Empty:
            pass
        self.after(80, self._relever)

    # ── Comètes ─────────────────────────────────────────────────────────────
    def actualiser_catalogue(self, forcer=False):
        self._lancer("Lecture des comètes au JPL…", lambda: jpl.catalogue(forcer),
                     self._catalogue_recu)

    def _catalogue_recu(self, rep):
        self.cometes, horodatage, avertissement = rep
        self.l_maj.configure(text=f"{len(self.cometes)} comètes, JPL lu le "
                             + time.strftime("%d/%m/%Y à %H:%M", time.localtime(horodatage)))
        self.etat.set(avertissement or "Choisissez une comète et un site.")
        self._remplir()

    def _remplir(self):
        texte = self.v_rech.get()
        if texte.strip():
            self.affichees = jpl.rechercher(self.cometes, texte)[:300]
        else:
            try:
                limite = float(self.v_mag.get().replace(",", "."))
            except ValueError:
                return                            # saisie en cours
            self.affichees = jpl.cometes_du_moment(self.cometes, date.today(), limite)
        self.liste.delete(*self.liste.get_children())
        for k, c in enumerate(self.affichees):
            tp = jpl.elements_sbdb(c).tp_proche(time.time() / 86400 + 2440587.5)
            try:
                quand = f"{datetime_de_jd(tp):%Y-%m-%d}"
            except (OverflowError, ValueError):
                quand = "—"
            self.liste.insert("", "end", iid=str(k), values=(
                c["full_name"], f"{c['mag']:.1f}" if "mag" in c else "", quand))

    def _choix_comete(self, _):
        if self.liste.selection():
            self.comete = self.affichees[int(self.liste.selection()[0])]
            for v, k in ((self.v_m1, "M1"), (self.v_k1, "K1")):
                v.set("" if self.comete[k] is None else f"{self.comete[k]:g}")
            self.etat.set(f"Comète choisie : {self.comete['full_name']}")

    # ── Site ────────────────────────────────────────────────────────────────
    def chercher_site(self):
        nom = self.v_site.get().strip()
        self._lancer(f"Recherche de « {nom} »…", lambda: lieux.chercher(nom),
                     lambda sites: self._poser_sites(sites, nom))

    def _poser_sites(self, sites, nom):
        self.sites, self.site_cherche = sites, nom.strip()
        self.c_site.configure(values=[
            f"{s.nom} ({s.lat:.3f}, {s.lon:.3f}) {s.detail}" for s in sites])
        self.c_site.current(0)
        s = sites[0]
        self.etat.set(f"{len(sites)} lieu(x) trouvé(s). Retenu : {s.nom}, {s.detail}")

    def _choisir_logo(self):
        self.logo = "" if self.logo else filedialog.askopenfilename(
            parent=self, title="Logo", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif")])
        self._maj_logo()

    def _maj_logo(self):
        self.b_logo.configure(text="Retirer logo" if self.logo else "Logo…")

    # ── Diagramme ───────────────────────────────────────────────────────────
    def tracer(self):
        if self.occupe:
            return
        if not self.comete:
            return self.etat.set("Choisissez d'abord une comète dans la liste.")
        try:
            debut = date.fromisoformat(self.v_debut.get().strip())
            fin = date.fromisoformat(self.v_fin.get().strip())
        except ValueError:
            return messagebox.showerror("Comètes", "Dates attendues au format AAAA-MM-JJ, "
                                        "par exemple 2026-12-01.", parent=self)
        try:
            m1, k1 = (float(v.get().replace(",", ".")) if v.get().strip() else None
                      for v in (self.v_m1, self.v_k1))
        except ValueError:
            return messagebox.showerror("Comètes", "M1 et K1 doivent être des nombres.",
                                        parent=self)
        c, nom = self.comete, self.v_site.get().strip()
        # Un nom modifié depuis la dernière recherche est résolu automatiquement.
        connu = self.sites[self.c_site.current()] if nom == self.site_cherche else None
        observatoire, logo = self.v_obs.get().strip(), self.logo

        def travail():
            sites = None if connu else lieux.chercher(nom)
            site = connu or sites[0]
            el, avert = jpl.elements_osculateurs(c, debut + (fin - debut) / 2)
            el = replace(el, m1=m1, k1=k1)
            res = calculer(el, site, debut, fin)
            return sites, res, tracer(res, observatoire, logo), avert, jpl.suivre(c)
        self._lancer(f"Calcul de {c['full_name']}…", travail,
                     lambda rep: self._afficher(rep, nom))

    def _afficher(self, rep, nom):
        sites, self.res, self.fig, avert, histo = rep
        if sites:
            self._poser_sites(sites, nom)
        if self.canevas:
            self.canevas.get_tk_widget().destroy()
        self.canevas = FigureCanvasTkAgg(self.fig, self.zone)
        w = self.canevas.get_tk_widget()
        w.configure(bg=FOND, highlightthickness=0)
        self.zone.update_idletasks()
        self.zone.bind("<Configure>", lambda _: self._ajuster())
        self._ajuster()
        self.canevas.mpl_connect("motion_notify_event", self._survol)
        self._remplir_tables(histo)
        for b in (self.b_image, self.b_csv):
            b.configure(state="normal")
        self.onglets.select(0)
        s = self.res.site
        self.etat.set(avert or f"{self.res.el.nom} depuis {s.nom} : survolez le diagramme "
                      "pour lire la position de la comète.")
        if self.res.el.m1 is None:
            self.etat.set(self.etat.get() + " Pas de M1 : magnitude non tracée.")

    def _ajuster(self):
        """Agrandit la figure sans déformer sa mise en page (même rapport, dpi variable)."""
        L, H = self.zone.winfo_width(), self.zone.winfo_height()
        if L < 50 or H < 50 or not self.canevas:
            return
        pouces = self.fig.get_size_inches()
        dpi = max(40, min(L / pouces[0], H / pouces[1]))
        w = self.canevas.get_tk_widget()
        w.place(relx=0.5, rely=0.5, anchor="center",
                width=int(pouces[0] * dpi), height=int(pouces[1] * dpi))
        self.fig.set_dpi(dpi)
        self.canevas.draw_idle()

    def _survol(self, ev):
        if ev.inaxes is self.fig.trace:
            self.etat.set(lecture(self.res, ev.xdata, ev.ydata))

    def _remplir_tables(self, histo):
        el, fmt = self.res.el, lambda v, n: "" if v is None else f"{v:.{n}f}"
        ligne = lambda source, ep, q, e, i, om, w, tp, m1, k1: (
            source, f"{datetime_de_jd(ep):%Y-%m-%d}", fmt(q, 6), fmt(e, 6), fmt(i, 4),
            fmt(om, 4), fmt(w, 4), f"{datetime_de_jd(tp):%Y-%m-%d %H:%M}", fmt(m1, 1), fmt(k1, 1))
        elements = [ligne(f"{el.source} (utilisés)", el.epoque, el.q, el.e, el.i, el.noeud,
                          el.peri, el.tp, el.m1, el.k1)]
        elements += [ligne(f"SBDB vu le {h['vu_le']}", h["epoch"], h["q"], h["e"], h["i"],
                           h["om"], h["w"], h["tp"], h["M1"], h["K1"]) for h in reversed(histo)]
        for t, lignes in ((self.t_pass, tables.passages(self.res, "comète")),
                          (self.t_eph, tables.ephemeride(self.res)), (self.t_hist, elements)):
            t.delete(*t.get_children())
            for l in lignes:
                t.insert("", "end", values=l)
            police = font.Font(font=ttk.Style(self).lookup("Treeview", "font") or "TkDefaultFont")
            for k, c in enumerate(t["columns"]):
                larg = max(police.measure(x) for x in [c, *{l[k] for l in lignes}])
                t.column(c, width=larg + self._px(24), minwidth=larg + self._px(12))

    # ── Exports ─────────────────────────────────────────────────────────────
    def _nom_fichier(self):
        brut = f"{self.res.el.nom}_{self.res.site.nom}_{self.res.dates[0]}"
        return re.sub(r"[^\w.-]+", "_", brut).strip("_")

    def exporter_image(self):
        chemin = filedialog.asksaveasfilename(
            parent=self, initialfile=self._nom_fichier() + ".png", defaultextension=".png",
            filetypes=[("Image PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if not chemin:
            return
        try:
            # Figure neuve : l'enregistrement ne dépend pas du zoom à l'écran.
            tracer(self.res, self.v_obs.get().strip(), self.logo).savefig(chemin, dpi=200)
        except (OSError, ValueError) as exc:
            return messagebox.showerror("Comètes", f"Enregistrement impossible : {exc}", parent=self)
        self.etat.set(f"Image enregistrée : {chemin}")

    def exporter_csv(self):
        chemin = filedialog.asksaveasfilename(
            parent=self, initialfile=self._nom_fichier() + "_instants.csv",
            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not chemin:
            return
        p = Path(chemin)
        eph = p.with_name(p.stem.removesuffix("_instants") + "_ephemeride.csv")
        try:
            tables.ecrire_csv(p, tables.COLONNES_PASSAGES, tables.passages(self.res))
            tables.ecrire_csv(eph, tables.COLONNES_EPHEM, tables.ephemeride(self.res))
        except OSError as exc:
            return messagebox.showerror("Comètes", f"Enregistrement impossible : {exc}", parent=self)
        self.etat.set(f"Tableaux enregistrés : {p.name} et {eph.name}")

    def _quitter(self):
        regl = {"observatoire": self.v_obs.get().strip(), "logo": self.logo}
        try:
            regl["mag_limite"] = float(self.v_mag.get().replace(",", "."))
        except ValueError:
            pass
        if self.sites:
            s = self.sites[self.c_site.current()]
            regl.update(site=vars(s), site_saisi=self.site_cherche)
        try:
            stockage.ecrire("reglages.json", regl)
        except OSError:
            pass
        self.destroy()


def lancer():
    try:                                          # netteté sur écran Windows haute densité
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)
    except (ImportError, AttributeError, OSError):
        pass
    Application().mainloop()
