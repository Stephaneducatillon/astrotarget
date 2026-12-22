"""Point d'entrée : ouvre l'application."""
import multiprocessing
import os
import sys
from pathlib import Path


def start() -> int:
    if getattr(sys, "frozen", False):
        # Application autonome : le code compilé est conservé dans le profil utilisateur
        base = os.environ.get("LOCALAPPDATA") or Path.home() / ".cache"
        os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(base) / "AstroStack" / "numba"))
    if len(sys.argv) == 3 and sys.argv[1] == "--autotest":
        # Contrôle automatique des versions empaquetées ; compte rendu dans le fichier donné
        import traceback

        from astrostack import selftest
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            try:
                selftest.run(lambda m: print(m, file=fh, flush=True))
                from astrostack.gui import app  # noqa: F401
            except BaseException:
                traceback.print_exc(file=fh)
                return 1
        return 0
    from astrostack.gui.app import main
    return main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(start())
