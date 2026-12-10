@echo off
setlocal
cd /d "%~dp0"
set "MS4ALL_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if exist ".venv\Scripts\python.exe" set "MS4ALL_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%MS4ALL_PYTHON%" set "MS4ALL_PYTHON=python"
"%MS4ALL_PYTHON%" -c "import reportlab" >nul 2>nul
if errorlevel 1 (
  echo Installez les dependances : python -m pip install -r requirements.txt
  pause
  exit /b 1
)
"%MS4ALL_PYTHON%" app.py --open
if errorlevel 1 pause
