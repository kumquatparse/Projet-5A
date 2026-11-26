@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement Python introuvable. Voir README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 interface_segmentation.py --ouvrir
if errorlevel 1 pause
