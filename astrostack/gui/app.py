"""Fenêtre principale."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel,
                               QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import __version__, io, process as X
from ..pipeline import Pipeline, classify, write_report
from .panels import FilesPanel, ProcessPanel, StackPanel, button
from .viewer import Histogram, Viewer
from .worker import Worker

STYLE = """
* { font-size: 13px; }
QMainWindow, QWidget { background: #161a22; color: #dfe4ee; }
#title { font-size: 17px; font-weight: 600; padding: 6px 0 2px 0; }
#note { color: #98a2b5; }
#warn { color: #ffcf70; }
#kind { font-weight: 600; }
#count { background: #2a3142; border-radius: 8px; padding: 1px 8px; color: #a9c9ff; }
#card { background: #1d222d; border-radius: 8px; }
#card QWidget { background: #1d222d; }
QPushButton, QToolButton { background: #2a3142; border: 1px solid #394259; border-radius: 6px; padding: 6px 12px; }
QToolButton { padding: 3px 8px; }
QPushButton:hover, QToolButton:hover { background: #35405a; }
QPushButton:checked, QToolButton:checked { background: #35507d; }
QPushButton:disabled, QToolButton:disabled { color: #626b7d; background: #1f2430; border-color: #2a3040; }
QPushButton#primary { background: #2f6fdb; border-color: #2f6fdb; color: white; font-weight: 600; padding: 9px 12px; }
#card QPushButton#primary { background: #2f6fdb; }
QPushButton#primary:hover { background: #4483ea; }
QPushButton#primary:disabled, #card QPushButton#primary:disabled { background: #27324a; border-color: #27324a; color: #7b869c; }
QPushButton#step { border: none; border-radius: 0; border-bottom: 3px solid transparent; background: transparent; padding: 11px 16px; font-weight: 600; }
QPushButton#step:checked { border-bottom-color: #4a8cff; color: #8fbcff; }
QListWidget, QTableWidget, QPlainTextEdit, QComboBox, QDoubleSpinBox { background: #0f1218; border: 1px solid #2c3345; border-radius: 5px; padding: 3px; }
QComboBox QAbstractItemView { background: #161a22; selection-background-color: #2f6fdb; }
QHeaderView::section { background: #1d222d; border: none; padding: 5px; }
QProgressBar { background: #0f1218; border: none; border-radius: 4px; height: 8px; }
QProgressBar::chunk { background: #4a8cff; border-radius: 4px; }
QTabBar::tab { background: transparent; padding: 6px 12px; color: #98a2b5; }
QTabBar::tab:selected { color: #dfe4ee; border-bottom: 2px solid #4a8cff; }
QTabWidget::pane { border: none; }
QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid #56617c; border-radius: 4px; background: #0f1218; }
QCheckBox::indicator:checked { background: #4a8cff; border-color: #8fbcff; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle { background: #394259; border-radius: 4px; min-height: 28px; min-width: 28px; margin: 1px; }
QScrollBar::handle:hover { background: #4d5a7a; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
"""
HISTORY_BYTES = 4e9


class Document:
    """Une image ouverte et son historique d'annulation."""

    def __init__(self, img, name):
        self.name = name
        self.states = [(img, "Image d'origine")]
        self.i = 0

    @property
    def img(self):
        return self.states[self.i][0]

    def push(self, img, label):
        del self.states[self.i + 1:]
        self.states.append((img, label))
        # On garde toujours l'original ; les étapes intermédiaires les plus vieilles partent
        while sum(s[0].data.nbytes for s in self.states) > HISTORY_BYTES and len(self.states) > 3:
            del self.states[1]
        self.i = len(self.states) - 1


class CombineDialog(QDialog):
    def __init__(self, docs, parent):
        super().__init__(parent)
        self.setWindowTitle("Assembler des canaux")
        self.docs = docs
        self.pal = QComboBox()
        for k, (n, _) in X.PALETTES.items():
            self.pal.addItem(n, k)
        lay = QVBoxLayout(self)
        lay.addWidget(self.pal)
        self.form = QFormLayout()
        lay.addLayout(self.form)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.pal.currentIndexChanged.connect(self._rows)
        self._rows()

    def _rows(self):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.sel = []
        for i, n in enumerate(X.PALETTES[self.pal.currentData()][1]):
            c = QComboBox()
            c.addItems([d.name for d in self.docs])
            # Devine le canal d'après le nom du filtre
            alias = {"Hα": ("ha", "h-alpha", "h"), "OIII": ("oiii", "o3", "o"), "SII": ("sii", "s2", "s"), "R": ("r", "red"), "V": ("g", "v", "green"),
                     "B": ("b", "blue"), "L": ("l", "lum", "luminance")}.get(n, ())
            j = next((j for a in alias for j, d in enumerate(self.docs) if d.name.lower() == a), min(i, len(self.docs) - 1))
            c.setCurrentIndex(j)
            self.sel.append(c)
            self.form.addRow(n, c)

    def result_image(self):
        return X.combine(self.pal.currentData(), [self.docs[c.currentIndex()].img for c in self.sel])


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"AstroStack {__version__}")
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self.docs: list[Document] = []
        self.cur: Document | None = None
        self.results = []
        self.smart = False                    # brutes d'un Seestar
        self.prefs = QSettings("AstroStack", "AstroStack")
        self.worker = Worker(self)

        self.files, self.stack, self.proc = FilesPanel(), StackPanel(), ProcessPanel()
        self.pages = QStackedWidget()
        steps = QHBoxLayout()
        steps.setSpacing(0)
        self.step_btns = []
        for i, (w, n) in enumerate(((self.files, "1 Images"), (self.stack, "2 Empilement"), (self.proc, "3 Traitement"))):
            self.pages.addWidget(w)
            b = QPushButton(n)
            b.setObjectName("step")
            b.setCheckable(True)
            b.clicked.connect(lambda _=0, i=i: self.go(i))
            steps.addWidget(b)
            self.step_btns.append(b)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addLayout(steps)
        ll.addWidget(self.pages, 1)
        left.setMinimumWidth(350)
        left.setMaximumWidth(470)

        self.view = Viewer()
        self.view.hint = "Glissez ici le dossier de votre séance\nou une image déjà empilée"
        bar = QHBoxLayout()
        self.doc_box = QComboBox()
        self.doc_box.setMinimumWidth(170)
        self.doc_box.currentIndexChanged.connect(self._doc_changed)
        self.undo_b = button("↶ Annuler", self.undo)
        self.redo_b = button("↷ Rétablir", self.redo)
        self.stf_b = QPushButton("Affichage étiré")
        self.stf_b.setCheckable(True)
        self.stf_b.setChecked(True)
        self.stf_b.setToolTip("Éclaircit l'affichage des images linéaires, sans modifier les données.")
        self.stf_b.toggled.connect(self.view.set_stretch)
        self.split_b = QPushButton("Avant / après")
        self.split_b.setCheckable(True)
        self.split_b.toggled.connect(self.view.set_split)
        self.save_b = button("Enregistrer…", self.save)
        for w in (self.doc_box, self.undo_b, self.redo_b):
            bar.addWidget(w)
        bar.addStretch()
        for w in (self.split_b, self.stf_b, button("Ajuster", self.view.fit), button("100 %", lambda: self.view.zoom_to(1.0)), self.save_b):
            bar.addWidget(w)

        self.tabs = QTabWidget()
        self.tabs.setMaximumHeight(210)
        self.log = QPlainTextEdit(readOnly=True)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self._open_row)
        self.hist_list = QListWidget()
        self.hist_list.itemClicked.connect(lambda _: self._jump(self.hist_list.currentRow()))
        self.tabs.addTab(self.log, "Journal")
        self.tabs.addTab(self.table, "Qualité des brutes")
        self.tabs.addTab(self.hist_list, "Historique")
        self.histo = Histogram()
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addLayout(bar)
        rl.addWidget(self.view, 1)
        rl.addWidget(self.histo)
        self.prog = QProgressBar()
        self.prog.setRange(0, 1000)
        self.prog.setTextVisible(False)
        self.prog_l = QLabel("")
        self.stop_b = button("Arrêter", self.worker.cancel)
        pr = QHBoxLayout()
        pr.addWidget(self.prog_l)
        pr.addWidget(self.prog, 1)
        pr.addWidget(self.stop_b)
        rl.addLayout(pr)
        rl.addWidget(self.tabs)
        sp = QSplitter()
        sp.addWidget(left)
        sp.addWidget(right)
        sp.setStretchFactor(1, 1)
        sp.setSizes([400, 1040])
        self.setCentralWidget(sp)

        self._menus()
        self.view.hovered.connect(self.statusBar().showMessage)
        self.view.cropped.connect(self._crop_selected)
        self.files.dropped.connect(self.classify)
        self.files.show_file.connect(self.open_image)
        self.files.changed.connect(self._summary)
        self.files.next.connect(lambda: self.go(1))
        self.stack.run.connect(self.run_stack)
        self.proc.auto.connect(self.run_auto)
        self.proc.preview.connect(self.run_preview)
        self.proc.apply.connect(self.run_apply)
        self.proc.cancel_preview.connect(self._refresh)
        self.worker.busy.connect(self._busy)
        self.worker.progress.connect(lambda f, m: (self.prog.setValue(int(f * 1000)), self.prog_l.setText(m)))
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.error.connect(self._error)
        self._busy(False)
        self._summary()
        self.go(0)
        self._refresh()

    # ── Interface ──
    def _menus(self):
        def act(menu, text, slot, key=None):
            a = QAction(text, self)
            a.triggered.connect(lambda: slot())
            if key:
                a.setShortcut(QKeySequence(key))
            menu.addAction(a)
        m = self.menuBar().addMenu("Fichier")
        act(m, "Ouvrir une image…", self.open_dialog, QKeySequence.StandardKey.Open)
        act(m, "Enregistrer…", self.save, QKeySequence.StandardKey.Save)
        act(m, "Exporter la qualité des brutes (tableur)…", self.save_report)
        m.addSeparator()
        act(m, "Quitter", self.close, QKeySequence.StandardKey.Quit)
        m = self.menuBar().addMenu("Édition")
        act(m, "Annuler", self.undo, QKeySequence.StandardKey.Undo)
        act(m, "Rétablir", self.redo, QKeySequence.StandardKey.Redo)
        m = self.menuBar().addMenu("Image")
        act(m, "Assembler des canaux (RVB, SHO, HOO, LRVB)…", self.combine)
        act(m, "Enregistrer la recette de traitement…", self.save_recipe)
        act(m, "Appliquer une recette…", self.load_recipe)

    def go(self, i):
        self.pages.setCurrentIndex(i)
        for j, b in enumerate(self.step_btns):
            b.setChecked(i == j)

    def _summary(self):
        n = {k: len(self.files.files(k)) for k in self.files.lists}
        t = f"{n['light']} brutes, {n['dark']} darks, {n['flat']} flats, {n['bias']} bias."
        miss = [w for k, w in (("dark", "darks : pixels chauds et signal thermique mal corrigés"), ("flat", "flats : vignettage et poussières resteront visibles")) if not n[k]]
        if n["light"] and self.smart and not n["dark"] and not n["flat"]:
            t += "\nSeestar reconnu : l'appareil ne fournit que des brutes, rien d'autre à ajouter."
        elif n["light"] and miss:
            t += "\nSans " + " ; sans ".join(miss) + "."
        self.stack.summary.setText(t)
        self.stack.go.setEnabled(n["light"] >= 2 and not self.worker.running)

    def _busy(self, on):
        for w in (self.prog, self.prog_l, self.stop_b):
            w.setVisible(on)
        self.prog.setValue(0)
        for w in (self.proc.auto_btn, self.proc.ap, self.proc.pv):
            w.setEnabled(not on and self.cur is not None)
        for w in (self.doc_box, self.files):
            w.setEnabled(not on)
        self._summary()
        self._buttons()

    def _buttons(self):
        c, free = self.cur, not self.worker.running
        self.undo_b.setEnabled(free and c is not None and c.i > 0)
        self.redo_b.setEnabled(free and c is not None and c.i < len(c.states) - 1)
        self.save_b.setEnabled(c is not None)
        self.hist_list.setEnabled(free)

    def _error(self, msg, detail):
        self.log.appendPlainText("✗ " + msg + ("\n" + detail if detail else ""))
        b = QMessageBox(QMessageBox.Icon.Warning, "AstroStack", msg, parent=self)
        if detail:
            b.setDetailedText(detail)
        b.open()

    def _refresh(self):
        c = self.cur
        img = c.img if c else None
        self.view.set_image(img, c.states[0][0] if c else None)
        if c and self.view.before is None and c.i > 0:
            # Recadré depuis l'origine : on compare à la première étape de même taille
            for s, _ in c.states[: c.i]:
                if s.shape[1:] == img.shape[1:]:
                    self.view.set_image(img, s)
                    break
        self.histo.set_image(img)
        self.proc.set_linear(bool(img.meta.get("linear")) if img else None)
        self.hist_list.clear()
        if c:
            self.hist_list.addItems([("● " if i == c.i else "   ") + n for i, (_, n) in enumerate(c.states)])
            self.hist_list.setCurrentRow(c.i)
        for w in (self.proc.auto_btn, self.proc.ap, self.proc.pv):
            w.setEnabled(not self.worker.running and c is not None)
        self._buttons()

    # ── Documents ──
    def add_doc(self, img, name):
        self.docs.append(Document(img, name))
        self.doc_box.addItem(name)
        self.doc_box.setCurrentIndex(len(self.docs) - 1)

    def _doc_changed(self, i):
        self.cur = self.docs[i] if 0 <= i < len(self.docs) else None
        self._refresh()

    def _jump(self, i):
        if self.cur and 0 <= i < len(self.cur.states) and not self.worker.running:
            self.cur.i = i
            self._refresh()

    def undo(self):
        if self.cur and self.cur.i > 0:
            self._jump(self.cur.i - 1)

    def redo(self):
        if self.cur:
            self._jump(self.cur.i + 1)

    def open_dialog(self):
        ext = " ".join("*" + e for e in sorted(io.ALL_EXT)) + " " + " ".join("*" + e.upper() for e in sorted(io.ALL_EXT))
        f, _ = QFileDialog.getOpenFileName(self, "Ouvrir une image", self.prefs.value("dir", ""), f"Images ({ext})")
        if f:
            self.open_image(f)

    def open_image(self, path):
        def job(progress, log):
            progress(0, f"Ouverture de {Path(path).name}")
            img = io.load(path)
            if img.meta.get("cfa"):
                from ..kernels import debayer_edge
                img.data = debayer_edge(img.data[0], io.cfa_array(img.meta.pop("cfa")))
            # Une brute ou un FITS est linéaire ; un PNG/JPEG est déjà étiré
            img.meta.setdefault("linear", Path(path).suffix.lower() not in io.PIC_EXT)
            return img
        self.worker.start(job, lambda img: self.add_doc(img, Path(path).stem))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        ps = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if len(ps) == 1 and Path(ps[0]).is_file():
            self.open_image(ps[0])
        elif ps:
            self.classify(ps)

    def classify(self, paths):
        def job(progress, log):
            progress(0, "Tri des fichiers…")
            fs = []
            for p in map(Path, paths):
                fs += io.scan(p) if p.is_dir() else [p] if p.suffix.lower() in io.ALL_EXT else []
            out = classify(fs, log, progress)
            smart = False
            if out["light"]:
                m = io.peek(out["light"][0])
                smart = bool(m.get("seestar"))
            return out, smart

        def done(res):
            groups, smart = res
            if not any(groups.values()):
                self._error("Aucune image reconnue dans cette sélection.", "")
                return
            self.smart = smart
            self.files.add(groups)
            self.go(0)
        self.worker.start(job, done)

    # ── Calculs ──
    def run_stack(self):
        s, g = self.stack.settings(), {k: self.files.files(k) for k in self.files.lists}
        auto = self.stack.auto.isChecked()
        kw = {k: w.get() for k, w in self.proc.a.items()}
        self.log.clear()
        self.tabs.setCurrentIndex(0)

        def job(progress, log):
            r = Pipeline(s, log, lambda f, m: progress(f * (0.85 if auto else 1), m)).run(g["light"], g["bias"], g["dark"], g["flat"], g["darkflat"])
            finals = []
            if auto and len(r) == 1:         # plusieurs filtres : à assembler d'abord
                finals = [self._auto(r[0].image, lambda f, m="": progress(0.85 + 0.15 * f, m), log, kw)]
            return r, finals

        def done(res):
            self.results, finals = res
            self.prefs.setValue("compiled", __version__)
            self._fill_table()
            names = [r.name if len(self.results) > 1 else (r.image.meta.get("object") or "Empilement") for r in self.results]
            for r, n in zip(self.results, names):
                self.add_doc(r.image, n)
            if finals:
                self._push_auto(finals[0])
            self.go(2)
            if len(self.results) > 1:
                self.log.appendPlainText("Plusieurs filtres empilés et alignés : menu Image → Assembler des canaux.")
        if self.prefs.value("compiled") != __version__:
            self.log.appendPlainText("Première utilisation : le moteur s'optimise pour votre processeur, comptez environ une minute de plus.")
        self.worker.start(job, done)

    @staticmethod
    def _auto(src, progress, log, kw):
        """(image recadrée, image finie) : la première sert au « avant / après »."""
        src = X.apply(src, "autocrop")
        return src, X.auto_process(src, progress, log, **kw)

    def _push_auto(self, pair):
        crop, img = pair
        if crop.shape != self.cur.img.shape:
            self.cur.push(crop, "Recadrage automatique")
        self.cur.push(img, "Traitement automatique")
        self._refresh()

    def run_auto(self, kw):
        c = self.cur
        # On repart de l'image linéaire la plus récente : la chaîne contient l'étirement
        src = next((s for s, _ in reversed(c.states[: c.i + 1]) if s.meta.get("linear")), None)
        if src is None:
            self._error("Cette image est déjà étirée : utilisez les outils un par un.", "")
            return
        self.worker.start(lambda p, log: self._auto(src, p, log, kw), self._push_auto)

    def run_apply(self, pid, kw):
        src, label = self.cur.img, X.PROCESSES[pid].label

        def job(progress, log):
            progress(0, label)
            return X.apply(src, pid, **kw)

        def done(img):
            self.cur.push(img, label)
            self._refresh()
        self.worker.start(job, done)

    def run_preview(self, pid, kw):
        src, label = self.cur.img, X.PROCESSES[pid].label

        def job(progress, log):
            progress(0, f"Aperçu : {label}")
            return X.apply(src, pid, **kw)

        def done(img):
            self.view.set_image(img, src)
            self.histo.set_image(img)
            self.split_b.setChecked(self.view.before is not None)
            self.statusBar().showMessage("Aperçu : cliquez sur Appliquer pour le conserver, ou changez d'outil pour l'abandonner.")
        self.worker.start(job, done)

    def _crop_selected(self, x, y, w, h):
        self.go(2)
        self.proc.select("crop")
        for k, v in dict(x=x, y=y, w=w, h=h).items():
            self.proc.widgets[k].set(v)

    def combine(self):
        if len(self.docs) < 2:
            self._error("Ouvrez ou empilez au moins deux images à assembler.", "")
            return
        d = CombineDialog(self.docs, self)
        if d.exec():
            try:
                img = d.result_image()
            except X.ProcessError as e:
                self._error(str(e), "")
                return
            self.add_doc(img, d.pal.currentText())

    # ── Tableau des brutes ──
    def _fill_table(self):
        rows = [f.row() for r in self.results for f in r.frames]
        self._row_paths = [f.path for r in self.results for f in r.frames]
        names = {"fichier": "Fichier", "filtre": "Filtre", "pose_s": "Pose (s)", "etoiles": "Étoiles", "fwhm_px": "FWHM (px)", "rondeur": "Rondeur",
                 "residu_px": "Alignement (px)", "poids": "Poids", "statut": "État"}
        t = self.table
        t.setColumnCount(len(names))
        t.setRowCount(len(rows))
        t.setHorizontalHeaderLabels(list(names.values()))
        for i, r in enumerate(rows):
            for j, k in enumerate(names):
                v = r[k]
                it = QTableWidgetItem("" if v is None else "✓" if v == "ok" else str(v))
                if r["statut"] != "ok":
                    it.setForeground(QColor("#ff9d7a"))
                t.setItem(i, j, it)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)

    def _open_row(self, i, _):
        self.open_image(self._row_paths[i])

    # ── Enregistrement ──
    def save(self):
        if not self.cur:
            return
        img = self.cur.img
        # (libellé, extension, bits)
        fm = [("FITS 32 bits (*.fits)", ".fits", 32), ("XISF 32 bits, PixInsight (*.xisf)", ".xisf", 32), ("TIFF 16 bits, Photoshop / GIMP (*.tif)", ".tif", 16),
              ("TIFF 32 bits (*.tif)", ".tif", 32), ("PNG 16 bits (*.png)", ".png", 16), ("JPEG, partage (*.jpg)", ".jpg", None)]
        first = fm[0] if img.meta.get("linear") else fm[2]
        start = Path(self.prefs.value("dir", "") or Path.home()) / (self.cur.name + first[1])
        f, sel = QFileDialog.getSaveFileName(self, "Enregistrer", str(start), ";;".join(x[0] for x in fm), first[0])
        if not f:
            return
        _, ext, bits = next(x for x in fm if x[0] == sel)
        # Le type choisi dans la liste l'emporte sur l'extension proposée d'office
        p = Path(f)
        p = p.with_suffix(ext) if p.suffix.lower() in io.ALL_EXT else p.with_name(p.name + ext)
        if str(p) != f and p.exists() and QMessageBox.question(self, "AstroStack", f"{p.name} existe déjà. Le remplacer ?") != QMessageBox.StandardButton.Yes:
            return
        self.save_to(p, bits)

    def save_to(self, path, bits=None):
        img = self.cur.img
        self.prefs.setValue("dir", str(Path(path).parent))

        def job(progress, log):
            progress(0, f"Enregistrement de {Path(path).name}")
            io.save(img, path, bits)
            log(f"Enregistré : {path}")
        self.worker.start(job, lambda _: None)

    def _write(self, fn):
        try:
            fn()
        except OSError as e:
            self._error(f"Enregistrement impossible : {e}", "")

    def save_report(self):
        if not self.results:
            self._error("Aucun empilement dans cette session.", "")
            return
        f, _ = QFileDialog.getSaveFileName(self, "Qualité des brutes", "brutes.csv", "CSV (*.csv)")
        if f:
            self._write(lambda: write_report(self.results, f))

    def save_recipe(self):
        steps = X.recipe(self.cur.img) if self.cur else []
        if not steps:
            self._error("Aucun traitement appliqué à cette image.", "")
            return
        f, _ = QFileDialog.getSaveFileName(self, "Recette", "recette.json", "Recette (*.json)")
        if f:
            self._write(lambda: Path(f).write_text(json.dumps(steps, indent=1, ensure_ascii=False), "utf-8"))

    def load_recipe(self):
        if not self.cur:
            self._error("Ouvrez d'abord une image.", "")
            return
        f, _ = QFileDialog.getOpenFileName(self, "Recette", "", "Recette (*.json)")
        if not f:
            return
        try:
            steps = json.loads(Path(f).read_text("utf-8"))
            if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
                raise ValueError
        except (OSError, ValueError):
            self._error("Ce fichier n'est pas une recette AstroStack.", "")
            return
        src = self.cur.img

        def done(img):
            self.cur.push(img, f"Recette {Path(f).stem}")
            self._refresh()
        self.worker.start(lambda p, log: X.replay(src, steps, p), done)

    def closeEvent(self, e):
        unsaved = any(len(d.states) > 1 for d in self.docs) or bool(self.results)
        if (self.worker.running or unsaved) and self.isVisible():
            if QMessageBox.question(self, "AstroStack", "Quitter AstroStack ? Les images non enregistrées seront perdues.") != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
        self.worker.shutdown()
        e.accept()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    pal = QPalette()
    for role, c in ((QPalette.ColorRole.Window, "#161a22"), (QPalette.ColorRole.Base, "#0f1218"), (QPalette.ColorRole.Text, "#dfe4ee"),
                    (QPalette.ColorRole.WindowText, "#dfe4ee"), (QPalette.ColorRole.Highlight, "#2f6fdb"), (QPalette.ColorRole.Button, "#2a3142"),
                    (QPalette.ColorRole.ButtonText, "#dfe4ee")):
        pal.setColor(role, QColor(c))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)
    w = MainWindow()
    w.show()
    return app.exec()
