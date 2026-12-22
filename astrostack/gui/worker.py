"""Exécution des calculs hors du thread de l'interface, une tâche à la fois."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, Signal

from ..io import ImageError
from ..pipeline import Cancelled, PipelineError
from ..process import ProcessError


class _Thread(QThread):
    progress = Signal(float, str)
    log = Signal(str)
    ok = Signal(object)
    failed = Signal(str, str)

    def __init__(self, fn, parent):
        super().__init__(parent)
        self.fn, self.stop = fn, False

    def report(self, f, msg=""):
        if self.stop:
            raise Cancelled
        self.progress.emit(float(f), msg)

    def run(self):
        try:
            r = self.fn(self.report, self.log.emit)
        except Cancelled:
            self.failed.emit("", "")
        except (ImageError, PipelineError, ProcessError) as e:
            self.failed.emit(str(e), "")
        except MemoryError:
            self.failed.emit("Mémoire insuffisante. Fermez d'autres applications ou réduisez l'échelle du drizzle.", "")
        except Exception as e:
            self.failed.emit(f"Erreur inattendue : {e}", traceback.format_exc())
        else:
            self.ok.emit(r)


class Worker(QObject):
    """Un seul calcul à la fois : les noyaux Numba ne sont pas réentrants."""
    busy = Signal(bool)
    progress = Signal(float, str)
    log = Signal(str)
    error = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.thread_ = None

    @property
    def running(self):
        return self.thread_ is not None

    def start(self, fn, done) -> bool:
        """Lance fn(progress, log) ; done(résultat) est appelé dans l'interface."""
        if self.running:
            return False
        t = self.thread_ = _Thread(fn, self)
        t.progress.connect(self.progress)
        t.log.connect(self.log)
        out = {}
        t.ok.connect(lambda r: out.update(ok=r))
        t.failed.connect(lambda m, d: out.update(err=(m, d)))

        def finished():
            # Libère le worker avant `done`, qui peut enchaîner un autre calcul
            self.thread_ = None
            t.deleteLater()
            self.busy.emit(False)
            if "ok" in out:
                done(out["ok"])
            elif out.get("err", ("", ""))[0]:
                self.error.emit(*out["err"])
            elif "err" in out:
                self.log.emit("Annulé.")
        t.finished.connect(finished)
        self.busy.emit(True)
        t.start()
        return True

    def cancel(self):
        if self.thread_:
            self.thread_.stop = True

    def shutdown(self):
        if self.thread_:
            self.thread_.stop = True
            self.thread_.wait(15000)
