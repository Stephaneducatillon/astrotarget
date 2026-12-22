# Recette PyInstaller : pyinstaller packaging/astrostack.spec
import pkgutil
import sys
from pathlib import Path

import imagecodecs

root = Path(SPECPATH).parent
# imagecodecs charge ses codecs à la demande : PyInstaller ne les voit pas seul
codecs = [f"imagecodecs.{m.name}" for m in pkgutil.iter_modules(imagecodecs.__path__) if m.name.startswith("_") and m.name != "__main__"]

a = Analysis([str(root / "astrostack" / "__main__.py")], pathex=[str(root)], hiddenimports=codecs,
             excludes=["astrostack.tests", "tkinter", "matplotlib", "pytest", "IPython"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="AstroStack", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="AstroStack")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="AstroStack.app", bundle_identifier="org.astrostack.app")
