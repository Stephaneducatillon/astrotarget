"""Préchargement d'une saison (F9) : télécharge et nettoie les sessions en Parquet.

Exemples :
    python scripts/preload.py 2025                 # qualifs, sprints et courses de 2025
    python scripts/preload.py 2025 --last          # seulement le dernier Grand Prix disputé
    python scripts/preload.py 2025 --practice      # inclut les essais libres
    python scripts/preload.py --size               # volume occupé par le stockage

À lancer après chaque Grand Prix par une tâche planifiée (cron de l'hébergeur
ou GitHub Actions). Une session déjà stockée n'est pas retéléchargée.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.model import DataUnavailableError, SessionKey  # noqa: E402
from data.repository import Repository  # noqa: E402

MAIN_SESSIONS = ("SQ", "SS", "S", "Q", "R")
PRACTICE = ("FP1", "FP2", "FP3")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("year", type=int, nargs="?")
    parser.add_argument("--last", action="store_true", help="seulement le dernier Grand Prix disputé")
    parser.add_argument("--event", help="un seul Grand Prix (nom exact)")
    parser.add_argument("--practice", action="store_true", help="inclure les essais libres")
    parser.add_argument("--size", action="store_true", help="afficher la taille du stockage")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    repo = Repository(memory_size=1, demo=False)
    if args.size or args.year is None:
        print(f"Stockage Parquet : {repo.store.size_bytes() / 1e6:.1f} Mo ({repo.store.root})")
        return 0

    events = [args.event] if args.event else repo.events(args.year)
    if args.last:
        events = events[-1:]
    wanted = MAIN_SESSIONS + (PRACTICE if args.practice else ())
    ok = failed = skipped = 0
    for event in events:
        for code in repo.sessions(args.year, event):
            if code not in wanted:
                continue
            key = SessionKey(args.year, event, code)
            if repo.store.exists(key):
                skipped += 1
                continue
            t = time.time()
            try:
                repo.get(key)
                ok += 1
                logging.info("✔ %s %s %s (%.0f s)", args.year, event, code, time.time() - t)
            except DataUnavailableError as exc:
                failed += 1
                logging.warning("✘ %s %s %s : %s", args.year, event, code, exc)
            except Exception as exc:  # noqa: BLE001 — on continue avec les autres sessions
                failed += 1
                logging.exception("✘ %s %s %s : %s", args.year, event, code, exc)
    print(f"Terminé : {ok} chargées, {skipped} déjà présentes, {failed} en échec. "
          f"Stockage : {repo.store.size_bytes() / 1e6:.1f} Mo")
    return 1 if failed and not ok else 0


if __name__ == "__main__":
    raise SystemExit(main())
