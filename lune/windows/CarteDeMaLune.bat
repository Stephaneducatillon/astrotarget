@echo off
rem Ouvre "Carte de ma Lune" dans sa propre fenetre, sans installation ni connexion.
setlocal
set "PAGE=%~dp0CarteDeMaLune.html"
if not exist "%PAGE%" goto absent
set "NAV=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if exist "%NAV%" goto fenetre
set "NAV=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
if exist "%NAV%" goto fenetre
set "NAV=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if exist "%NAV%" goto fenetre
rem Ni Edge ni Chrome : navigateur par defaut
start "" "%PAGE%"
exit /b
:fenetre
start "" "%NAV%" --app="file:///%PAGE%" --window-size=1400,950
exit /b
:absent
echo CarteDeMaLune.html est introuvable. Gardez les deux fichiers dans le meme dossier
echo (si vous avez telecharge un ZIP, faites d'abord "Extraire tout").
pause
