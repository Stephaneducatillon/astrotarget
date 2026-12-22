#!/bin/bash
# macOS et Linux : double-cliquer pour lancer AstroStack.
cd "$(dirname "$0")" || exit 1
VENV="$HOME/.astrostack/python"
if [ ! -f "$VENV/installe.txt" ]; then
  echo "Première utilisation : installation d'AstroStack (quelques minutes, Internet requis)..."
  if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "Python 3.10 ou plus récent est nécessaire : https://www.python.org/downloads/"
    read -r -p "Appuyez sur Entrée pour fermer."
    exit 1
  fi
  if ! { python3 -m venv "$VENV" && "$VENV/bin/python" -m pip install -r astrostack/requirements.txt; }; then
    echo "L'installation a échoué. Vérifiez votre connexion Internet puis recommencez."
    read -r -p "Appuyez sur Entrée pour fermer."
    exit 1
  fi
  echo ok > "$VENV/installe.txt"
fi
exec "$VENV/bin/python" -m astrostack
