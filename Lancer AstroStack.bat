@echo off
chcp 65001 >nul
title AstroStack
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\AstroStack\python"
if exist "%VENV%\installe.txt" goto lancer

echo Première utilisation : installation d'AstroStack (quelques minutes, Internet requis)...
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if errorlevel 1 (
  echo.
  echo Python 3.10 ou plus récent est nécessaire.
  echo La page de téléchargement va s'ouvrir : installez-le en cochant "Add python.exe to PATH",
  echo puis double-cliquez de nouveau sur ce fichier.
  start https://www.python.org/downloads/
  pause
  exit /b 1
)
%PY% -m venv "%VENV%" || goto erreur
"%VENV%\Scripts\python.exe" -m pip install -r astrostack\requirements.txt || goto erreur
echo ok> "%VENV%\installe.txt"

:lancer
start "" "%VENV%\Scripts\pythonw.exe" -m astrostack
exit /b 0

:erreur
echo.
echo L'installation a échoué. Vérifiez votre connexion Internet puis recommencez.
pause
exit /b 1
