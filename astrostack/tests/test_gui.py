"""Parcours complet dans la vraie fenêtre, sans écran."""
import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog

from astrostack import io, process as X
from astrostack.gui.app import MainWindow

from . import synth


@pytest.fixture
def win(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    w.errors = []
    w._error = lambda m, d="": w.errors.append(m + d)
    w.worker.error.disconnect()
    w.worker.error.connect(w._error)
    w.resize(1300, 850)
    yield w
    w.worker.shutdown()
    app.processEvents()


def wait(w, seconds=120):
    loop = QEventLoop()
    t = QTimer()
    t.timeout.connect(lambda: None if w.worker.running else loop.quit())
    t.start(20)
    QTimer.singleShot(seconds * 1000, loop.quit)
    loop.exec()
    assert not w.worker.running


def test_folder_to_final_image(win, tmp_path, monkeypatch):
    synth.session(tmp_path / "nuit", synth.Sky(), n=6, ncal=4)
    win.classify([str(tmp_path / "nuit")])
    wait(win)
    assert [win.files.counts[k].text() for k in ("light", "dark", "flat", "bias")] == ["6", "4", "4", "4"]
    win.files.go.click()
    win.stack.go.click()
    wait(win)
    assert not win.errors
    assert win.table.rowCount() == 6
    assert [n for _, n in win.cur.states] == ["Image d'origine", "Recadrage automatique", "Traitement automatique"]
    assert win.view.before is win.cur.states[1][0]
    assert win.cur.img.meta["linear"] is False
    assert not win.grab().isNull()
    # annuler, rétablir
    win.undo_b.click()
    assert win.cur.img.meta["linear"] is True
    win.redo_b.click()
    # aperçu : ne change pas le document ; appliquer : si
    before = win.cur.img
    win.proc.select("saturation")
    win.proc.pv.click()
    wait(win)
    assert win.cur.img is before and win.view.img is not before
    win.proc.ap.click()
    wait(win)
    assert win.cur.states[-1][1] == "Saturation"
    # enregistrement : le type choisi l'emporte sur l'extension
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "m42.tif"), "JPEG, partage (*.jpg)"))
    win.save_b.click()
    wait(win)
    assert io.load(tmp_path / "m42.jpg").shape == win.cur.img.shape
    # recette
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "r.json"), ""))
    win.save_recipe()
    assert json.loads((tmp_path / "r.json").read_text("utf-8"))[-1]["id"] == "saturation"


def test_every_tool_from_the_panel(win):
    img = synth.image(synth.Sky().scene() + 0.02 + np.random.default_rng(0).normal(0, 5e-4, (3, 400, 600)))
    win.add_doc(X.apply(img, "autostretch"), "a")
    for pid in X.PROCESSES:
        win.proc.select(pid)
        assert win.proc.pid == pid
        win.proc.ap.click()
        wait(win)
        assert not win.errors, pid
        win._jump(0)


def test_errors_are_shown(win, tmp_path):
    (tmp_path / "x.fits").write_bytes(b"rien")
    win.open_image(str(tmp_path / "x.fits"))
    wait(win)
    assert "x.fits" in win.errors[0]
    (tmp_path / "vide").mkdir()
    win.classify([str(tmp_path / "vide")])
    wait(win)
    assert "Aucune image" in win.errors[1]


def test_cancel(win, tmp_path):
    f, _, _ = synth.session(tmp_path / "s", synth.Sky(), n=8, ncal=1)
    win.files.add({"light": f["lights"]})
    win.stack.go.click()
    win.worker.cancel()
    wait(win)
    assert not win.errors and not win.docs
    assert "Annulé" in win.log.toPlainText()
