@echo off
chcp 65001 >nul
title Desinstallation de Transit ISS
choice /c ON /m "Supprimer Transit ISS de ce PC"
if errorlevel 2 exit /b 0
powershell -NoProfile -ExecutionPolicy Bypass -Command "foreach ($d in 'Desktop','Programs') { Remove-Item -ErrorAction SilentlyContinue (Join-Path ([Environment]::GetFolderPath($d)) 'Transit ISS.lnk') }"
if exist "%LOCALAPPDATA%\TransitISS-donnees" rmdir /s /q "%LOCALAPPDATA%\TransitISS-donnees"
echo Transit ISS est supprime. Python reste installe.
pause
cd /d "%TEMP%"
if exist "%LOCALAPPDATA%\TransitISS" (goto) 2>nul & rmdir /s /q "%LOCALAPPDATA%\TransitISS"
