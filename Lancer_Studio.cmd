@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Environnement Python introuvable. Consulte studio_tablette\README.md.
  pause
  exit /b 1
)
start "Studio Tablette" ".venv\Scripts\pythonw.exe" -X utf8 -m studio_tablette
