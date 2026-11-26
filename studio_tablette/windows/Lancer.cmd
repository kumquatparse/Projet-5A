@echo off
setlocal
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\python.exe" (
  echo Environnement .venv introuvable. Consulte le guide du Studio Tablette.
  pause
  exit /b 1
)

rem Le processus reste au premier plan pour afficher les exceptions Python.
".venv\Scripts\python.exe" -u -X utf8 -m studio_tablette
set "code_studio=%ERRORLEVEL%"
if not "%code_studio%"=="0" pause
exit /b %code_studio%
