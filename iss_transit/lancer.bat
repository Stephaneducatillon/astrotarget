@echo off
chcp 65001 >nul
title Transit ISS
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
echo Python 3 est introuvable. Lancez d'abord installer.bat.
pause
exit /b 1

:fin
if errorlevel 1 pause
