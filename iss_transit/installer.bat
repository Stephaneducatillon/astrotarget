@echo off
chcp 65001 >nul
title Installation de Transit ISS
cd /d "%~dp0"
set "DEST=%LOCALAPPDATA%\TransitISS"

echo.
echo   Installation de Transit ISS
echo   ---------------------------
echo.

if not exist "web\index.html" (
  echo Fichiers manquants : extrayez tout le fichier ZIP avant de lancer installer.bat.
  goto echec
)

rem --- 1. Python ---
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 goto python_ok
python -c "import sys; sys.exit(sys.version_info[0] != 3)" >nul 2>&1
if not errorlevel 1 goto python_ok

echo Python 3 n'est pas installe sur ce PC.
where winget >nul 2>&1
if errorlevel 1 goto python_manuel
choice /c ON /m "L'installer maintenant depuis Microsoft winget"
if errorlevel 2 goto python_manuel
winget install -e --id Python.Python.3.13 --scope user
if errorlevel 1 goto python_manuel
echo.
echo Python est installe. Fermez cette fenetre puis relancez installer.bat.
pause
exit /b 0

:python_manuel
echo Installez Python depuis https://www.python.org/downloads/
echo en cochant "Add python.exe to PATH", puis relancez installer.bat.
goto echec

:python_ok
echo [1/3] Python 3 : OK

rem --- 2. Copie des fichiers ---
if /i "%~dp0"=="%DEST%\" goto copie_ok
robocopy "%~dp0web" "%DEST%\web" /MIR /NJH /NJS /NFL /NDL /NP >nul
if errorlevel 8 goto copie_ko
for %%F in (serveur.py lancer.bat installer.bat desinstaller.bat README.md) do (
  copy /y "%~dp0%%F" "%DEST%\" >nul || goto copie_ko
)
:copie_ok
echo [2/3] Fichiers copies dans %DEST%

rem --- 3. Raccourcis Bureau et menu Demarrer ---
powershell -NoProfile -ExecutionPolicy Bypass -Command "$w = New-Object -ComObject WScript.Shell; foreach ($d in 'Desktop','Programs') { $s = $w.CreateShortcut((Join-Path ([Environment]::GetFolderPath($d)) 'Transit ISS.lnk')); $s.TargetPath = Join-Path $env:DEST 'lancer.bat'; $s.WorkingDirectory = $env:DEST; $s.IconLocation = Join-Path $env:DEST 'web\icone.ico'; $s.WindowStyle = 7; $s.Save() }"
if errorlevel 1 (
  echo Raccourcis non crees. Lancez directement %DEST%\lancer.bat
) else (
  echo [3/3] Raccourcis crees sur le Bureau et dans le menu Demarrer
)
echo.
echo Installation terminee. L'application va s'ouvrir dans votre navigateur.
start "Transit ISS" /min "%DEST%\lancer.bat"
pause
exit /b 0

:copie_ko
echo La copie des fichiers vers %DEST% a echoue.
:echec
echo.
pause
exit /b 1
