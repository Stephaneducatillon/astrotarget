@echo off
chcp 65001 >nul
title Portail Astro
cd /d "%~dp0"
set "PYTHONUTF8=1"

py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 (
  py -3 serveur.py
  goto fin
)
python -c "import sys; sys.exit(sys.version_info[0] != 3)" >nul 2>&1
if not errorlevel 1 (
  python serveur.py
  goto fin
)
echo Python 3 est introuvable. Installez-le depuis https://www.python.org/downloads/
echo en cochant "Add python.exe to PATH", puis relancez ce fichier.
pause
exit /b 1

:fin
if errorlevel 1 pause
