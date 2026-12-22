"""Assemble l'application en un seul fichier HTML autonome : python outils/assembler.py"""
import re
from pathlib import Path

R = Path(__file__).resolve().parent.parent
page = (R / "index.html").read_text(encoding="utf-8")
page = page.replace('<link rel="stylesheet" href="style.css">',
                    "<style>\n" + (R / "style.css").read_text(encoding="utf-8") + "</style>")


def script(m):
    code = (R / m[1]).read_text(encoding="utf-8")
    return "<script>\n" + re.sub(r"</(script)", r"<\\/\1", code, flags=re.I) + "\n</script>"


page = re.sub(r'<script src="([^"]+)"></script>', script, page)
sortie = R / "windows" / "CarteDeMaLune.html"
sortie.parent.mkdir(exist_ok=True)
sortie.write_text(page, encoding="utf-8", newline="\n")
print(sortie, sortie.stat().st_size // 1024, "Ko")
