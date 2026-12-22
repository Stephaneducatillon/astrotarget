"""Panneaux : 1. Images, 2. Empilement, 3. Traitement."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QListWidget, QPushButton, QScrollArea, QSlider, QToolButton, QVBoxLayout, QWidget)

from .. import io, process as X
from ..integrate import METHODS
from ..pipeline import Settings

KINDS = [("light", "Brutes (lights)", "Vos photos de l'objet. Indispensable."),
         ("dark", "Darks", "Capuchon fermé, même pose et température que les brutes. Retire le signal thermique."),
         ("flat", "Flats", "Fond uniforme et lumineux. Retire vignettage et poussières."),
         ("bias", "Bias / offsets", "Capuchon fermé, pose la plus courte possible."),
         ("darkflat", "Darks de flats", "Capuchon fermé, même pose que les flats. Remplace les bias.")]


def title(text):
    w = QLabel(text)
    w.setObjectName("title")
    return w


def note(text):
    w = QLabel(text)
    w.setObjectName("note")
    w.setWordWrap(True)
    return w


def button(text, slot, primary=False, tip=""):
    b = QPushButton(text)
    b.clicked.connect(lambda: slot())
    b.setToolTip(tip)
    if primary:
        b.setObjectName("primary")
    return b


def scrolled(inner):
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setFrameShape(QFrame.Shape.NoFrame)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    s.setWidget(inner)
    return s


class Slider(QWidget):
    """Curseur + valeur éditable."""
    changed = Signal()

    def __init__(self, p: X.P):
        super().__init__()
        self.p = p
        self.box = QDoubleSpinBox()
        self.box.setDecimals(p.decimals)
        self.box.setRange(p.lo, p.hi)
        self.box.setSingleStep(max((p.hi - p.lo) / 100, 10 ** -p.decimals))
        self.box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.box.setFixedWidth(66)
        self.sl = QSlider(Qt.Orientation.Horizontal)
        self.sl.setRange(0, 1000)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.sl, 1)
        lay.addWidget(self.box)
        self.box.valueChanged.connect(self._from_box)
        self.sl.valueChanged.connect(lambda v: self.box.setValue(p.lo + (p.hi - p.lo) * v / 1000))
        self.set(p.default)

    def _from_box(self, v):
        self.sl.blockSignals(True)
        self.sl.setValue(round((v - self.p.lo) / (self.p.hi - self.p.lo) * 1000))
        self.sl.blockSignals(False)
        self.changed.emit()

    def set(self, v):
        self.box.setValue(float(v))
        self._from_box(self.box.value())

    def get(self):
        v = self.box.value()
        return int(v) if self.p.decimals == 0 else v


class Toggle(QCheckBox):
    changed = Signal()

    def __init__(self, p):
        super().__init__(p.label)
        self.toggled.connect(self.changed)
        self.setChecked(p.default)
        self.set, self.get = self.setChecked, self.isChecked


class Choice(QComboBox):
    changed = Signal()

    def __init__(self, choices, default=None):
        super().__init__()
        for k, v in choices.items():
            self.addItem(v, k)
        self.set(default if default is not None else next(iter(choices)))
        self.currentIndexChanged.connect(lambda _: self.changed.emit())

    def set(self, v):
        self.setCurrentIndex(max(self.findData(v), 0))

    def get(self):
        return self.currentData()

    def wheelEvent(self, e):                 # la molette fait défiler le panneau
        e.ignore()


def make_param(p: X.P):
    return Choice(p.choices, p.default) if p.choices else Toggle(p) if isinstance(p.default, bool) else Slider(p)


class FilesPanel(QWidget):
    """Étape 1 : déposer les fichiers, triés automatiquement."""
    changed = Signal()
    dropped = Signal(list)                   # chemins à classer
    show_file = Signal(str)
    next = Signal()

    def __init__(self):
        super().__init__()
        self.lists, self.counts = {}, {}
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.addWidget(title("1 · Vos images"))
        lay.addWidget(note("Choisissez le dossier de votre nuit, ou glissez-le ici : brutes, darks, flats et bias sont triés automatiquement."))
        lay.addWidget(button("Choisir un dossier…", self._folder, True))
        for k, name, tip in KINDS:
            head = QHBoxLayout()
            lab = QLabel(name)
            lab.setObjectName("kind")
            lab.setToolTip(tip)
            cnt = self.counts[k] = QLabel("0")
            cnt.setObjectName("count")
            head.addWidget(lab)
            head.addWidget(cnt)
            head.addStretch()
            add = QToolButton(text="Ajouter")
            add.clicked.connect(lambda _=0, k=k: self._add(k))
            clr = QToolButton(text="Vider")
            clr.clicked.connect(lambda _=0, k=k: (self.lists[k].clear(), self._update()))
            head.addWidget(add)
            head.addWidget(clr)
            lay.addLayout(head)
            lw = self.lists[k] = QListWidget()
            lw.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
            lw.setToolTip(tip + "\nDouble-clic : afficher. Suppr : retirer.")
            lw.setFixedHeight(110 if k == "light" else 52)
            lw.itemActivated.connect(lambda it: self.show_file.emit(it.data(Qt.ItemDataRole.UserRole)))
            lw.keyPressEvent = lambda e, lw=lw: self._key(lw, e)
            lay.addWidget(lw)
        lay.addStretch()
        out = QVBoxLayout(self)
        out.setContentsMargins(0, 0, 0, 0)
        out.addWidget(scrolled(inner), 1)
        self.go = button("Continuer : empilement  →", self.next.emit, True)
        out.addWidget(self.go)
        self.setAcceptDrops(True)
        self._update()

    def _key(self, lw, e):
        if e.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            for it in lw.selectedItems():
                lw.takeItem(lw.row(it))
            self._update()
        else:
            QListWidget.keyPressEvent(lw, e)

    def _folder(self):
        d = QFileDialog.getExistingDirectory(self, "Dossier de la séance")
        if d:
            self.dropped.emit([d])

    def _add(self, kind):
        ext = " ".join("*" + e for e in sorted(io.ALL_EXT)) + " " + " ".join("*" + e.upper() for e in sorted(io.ALL_EXT))
        fs, _ = QFileDialog.getOpenFileNames(self, "Ajouter des images", "", f"Images ({ext})")
        self.add({kind: fs})

    def add(self, groups):
        for k, paths in groups.items():
            have = set(self.files(k))
            for p in paths:
                if p not in have:
                    self.lists[k].addItem(Path(p).name)
                    it = self.lists[k].item(self.lists[k].count() - 1)
                    it.setData(Qt.ItemDataRole.UserRole, p)
                    it.setToolTip(p)
        self._update()

    def files(self, kind):
        lw = self.lists[kind]
        return [lw.item(i).data(Qt.ItemDataRole.UserRole) for i in range(lw.count())]

    def _update(self):
        for k, c in self.counts.items():
            c.setText(str(self.lists[k].count()))
        self.go.setEnabled(self.lists["light"].count() >= 2)
        self.changed.emit()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.dropped.emit([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])


class StackPanel(QWidget):
    """Étape 2 : trois préréglages, et les réglages avancés repliés."""
    run = Signal()
    PRESETS = {"fast": ("Rapide", "Aperçu : normalisation simple.", dict(normalization="global", weighting="noise")),
               "best": ("Qualité (conseillé)", "Normalisation locale, pondération des meilleures brutes, rejet des satellites et avions.", {}),
               "detail": ("Détail maximal (drizzle ×2)", "Pour 40 brutes ou plus, décalées entre elles (dithering) et peu échantillonnées. "
                          "Plus long, fichier 4 fois plus gros.", dict(drizzle=2.0))}

    def __init__(self):
        super().__init__()
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.addWidget(title("2 · Empilement"))
        self.summary = note("")
        lay.addWidget(self.summary)
        self.preset = Choice({k: v[0] for k, v in self.PRESETS.items()}, "best")
        lay.addWidget(self.preset)
        self.desc = note("")
        lay.addWidget(self.desc)
        self.auto = QCheckBox("Enchaîner avec le traitement automatique")
        self.auto.setChecked(True)
        lay.addWidget(self.auto)
        self.more = QToolButton(text="▸ Réglages avancés")
        self.more.setCheckable(True)
        lay.addWidget(self.more)
        self.adv = QFrame()
        form = QFormLayout(self.adv)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        s = Settings()
        num = lambda label, d, lo, hi, dec: Slider(X.P("", label, d, lo, hi, dec))
        self.w = {
            "cfa": ("Capteur couleur", Choice({"auto": "Détection automatique", "none": "Monochrome", **{c: "Matrice " + c for c in io.CFA_PATTERNS}})),
            "rejection": ("Rejet des pixels aberrants", Choice(METHODS)),
            "kappa_low": ("Seuil bas (0 = automatique)", num("", 0, 0, 10, 1)),
            "kappa_high": ("Seuil haut (0 = automatique)", num("", 0, 0, 10, 1)),
            "combine": ("Combinaison", Choice({"mean": "Moyenne pondérée", "median": "Médiane"})),
            "normalization": ("Normalisation", Choice({"local": "Locale", "global": "Globale", "none": "Aucune"})),
            "weighting": ("Pondération", Choice({"psf": "Bruit et finesse des étoiles", "noise": "Bruit", "none": "Aucune"})),
            "model": ("Déformation de l'image", Choice({"auto": "Automatique", "similarity": "Rotation + décalage", "affine": "Affine",
                                                       "homography": "Perspective", "poly3": "Distorsion optique (degré 3)"})),
            "drizzle": ("Drizzle", Choice({0.0: "Désactivé", 1.0: "×1 (Bayer drizzle)", 1.5: "×1,5", 2.0: "×2", 3.0: "×3"})),
            "pixfrac": ("Drizzle : taille du pixel déposé", num("", s.pixfrac, 0.3, 1, 2)),
            "filter_sigma": ("Exclusion des mauvaises brutes (0 = jamais)", num("", s.filter_sigma, 0, 6, 1)),
            "cosmetic": ("Pixels chauds", Toggle(X.P("", "Corriger les pixels chauds et froids", True))),
            "compact": ("Fichiers temporaires", Toggle(X.P("", "Compacts (2 fois moins de disque)", False)))}
        for label, w in self.w.values():
            form.addRow(label, w)
        self.cache = ""
        self.cache_btn = button("Dossier temporaire : système", self._pick_cache, tip="Choisissez un disque rapide avec beaucoup de place.")
        form.addRow(self.cache_btn)
        self.adv.hide()
        lay.addWidget(self.adv)
        lay.addStretch()
        self.more.toggled.connect(lambda on: (self.adv.setVisible(on), self.more.setText(("▾" if on else "▸") + " Réglages avancés")))
        self.preset.changed.connect(self._preset)
        out = QVBoxLayout(self)
        out.setContentsMargins(0, 0, 0, 0)
        out.addWidget(scrolled(inner), 1)
        self.go = button("Empiler", self.run.emit, True)
        out.addWidget(self.go)
        self._preset()

    def _pick_cache(self):
        d = QFileDialog.getExistingDirectory(self, "Dossier temporaire")
        if d:
            self.cache = d
            self.cache_btn.setText(f"Dossier temporaire : {d}")

    def _preset(self):
        _, desc, over = self.PRESETS[self.preset.get()]
        self.desc.setText(desc)
        base = Settings()
        for k in ("rejection", "kappa_low", "kappa_high", "combine", "normalization", "weighting", "model", "drizzle", "pixfrac", "filter_sigma"):
            self.w[k][1].set(over.get(k, getattr(base, k)))

    def settings(self):
        return Settings(cache_dir=self.cache, **{k: w.get() for k, (_, w) in self.w.items()})


class ProcessPanel(QWidget):
    """Étape 3 : traitement en un clic, puis outils avec aperçu."""
    auto = Signal(dict)
    preview = Signal(str, dict)
    apply = Signal(str, dict)
    cancel_preview = Signal()

    def __init__(self):
        super().__init__()
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.addWidget(title("3 · Traitement"))
        lay.addWidget(note("En un clic : gradient, couleurs, netteté, bruit, étirement. Chaque étape reste annulable ensuite."))
        box = QFrame()
        box.setObjectName("card")
        f = QFormLayout(box)
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.a = {"target": Slider(X.P("", "", 0.18, 0.08, 0.35)), "denoise": Slider(X.P("", "", 0.7)), "saturation": Slider(X.P("", "", 0.5, 0, 2)),
                  "deconv": Toggle(X.P("", "Resserrer les étoiles et les détails", True))}
        for k, l in (("target", "Luminosité"), ("denoise", "Réduction du bruit"), ("saturation", "Couleurs")):
            f.addRow(l, self.a[k])
        f.addRow(self.a["deconv"])
        self.auto_btn = button("✨  Traitement automatique", lambda: self.auto.emit({k: w.get() for k, w in self.a.items()}), True)
        f.addRow(self.auto_btn)
        lay.addWidget(box)
        lay.addWidget(title("Outils"))
        self.tool = QComboBox()
        self.tool.setMaxVisibleItems(40)
        group = None
        for p in X.PROCESSES.values():
            if p.group != group:
                group = p.group
                self.tool.addItem(f"— {group} —")
                self.tool.model().item(self.tool.count() - 1).setEnabled(False)
            self.tool.addItem("   " + p.label, p.id)
        self.tool.wheelEvent = lambda e: e.ignore()
        lay.addWidget(self.tool)
        self.tip = note("")
        lay.addWidget(self.tip)
        self.warn = note("")
        self.warn.setObjectName("warn")
        lay.addWidget(self.warn)
        self.holder = QVBoxLayout()
        lay.addLayout(self.holder)
        row = QGridLayout()
        self.pv = button("Aperçu", lambda: self.preview.emit(self.pid, self.values()), tip="Calcule sur la partie visible, sans modifier l'image.")
        self.ap = button("Appliquer", lambda: self.apply.emit(self.pid, self.values()), True)
        self.rs = button("Valeurs par défaut", self.reset)
        row.addWidget(self.pv, 0, 0)
        row.addWidget(self.ap, 0, 1)
        row.addWidget(self.rs, 1, 0, 1, 2)
        lay.addLayout(row)
        lay.addStretch()
        out = QVBoxLayout(self)
        out.setContentsMargins(0, 0, 0, 0)
        out.addWidget(scrolled(inner))
        self.form, self.widgets, self.pid, self.linear = None, {}, "", None
        self.tool.currentIndexChanged.connect(self._build)
        self.select("gradient")

    def select(self, pid):
        i = self.tool.findData(pid)
        if i != self.tool.currentIndex():
            self.tool.setCurrentIndex(i)
        elif self.form is None:
            self._build()

    def _build(self):
        pid = self.tool.currentData()
        if not pid:
            return
        self.cancel_preview.emit()
        self.pid = pid
        pr = X.PROCESSES[pid]
        if self.form:
            self.holder.removeWidget(self.form)
            self.form.hide()
            self.form.deleteLater()
        self.form = QWidget()
        f = QFormLayout(self.form)
        f.setContentsMargins(0, 0, 0, 0)
        f.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.widgets = {}
        for p in pr.params:
            w = self.widgets[p.key] = make_param(p)
            w.setToolTip(p.tip)
            f.addRow(w) if isinstance(w, Toggle) else f.addRow(p.label, w)
        self.holder.addWidget(self.form)
        self.tip.setText(pr.tip)
        self.tip.setVisible(bool(pr.tip))
        self.set_linear(self.linear)

    def set_linear(self, linear):
        """Prévient quand un outil n'est pas prévu pour l'état de l'image."""
        self.linear = linear
        need = X.PROCESSES[self.pid].linear if self.pid else None
        msg = ""
        if linear is not None and need is not None and need != linear:
            msg = "⚠ Outil prévu avant l'étirement ; l'image est déjà étirée." if need else "⚠ Étirez d'abord l'image (outils « Étirement »)."
        self.warn.setText(msg)
        self.warn.setVisible(bool(msg))

    def values(self):
        return {k: w.get() for k, w in self.widgets.items()}

    def reset(self):
        for p in X.PROCESSES[self.pid].params:
            self.widgets[p.key].set(p.default)

    def sizeHint(self):
        return QSize(340, 600)
