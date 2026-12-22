@echo off
rem Installe puis lance l application (Python 3.10 ou plus recent requis).
cd /d "%~dp0"
set "PY=.venv-cometes\Scripts"
if exist "%PY%\installation_ok" goto lancer
echo Premiere utilisation : installation en cours...
py -3 -m venv .venv-cometes 2>nul || python -m venv .venv-cometes || goto sans_python
"%PY%\python.exe" -m pip install -r cometes\requirements.txt || goto echec
echo ok>"%PY%\installation_ok"
:lancer
start "" "%PY%\pythonw.exe" comete_app.py
exit /b 0
:sans_python
echo Python est introuvable. Installez-le depuis https://www.python.org/downloads/
pause
exit /b 1
:echec
echo L installation des modules a echoue. Verifiez la connexion Internet puis relancez.
pause
exit /b 1
