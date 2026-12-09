@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ==== PREVISION++ : prevision de la demande ====
echo.
if "%~1"=="" (
  echo Glissez votre fichier Excel ou CSV sur ce lanceur,
  echo ou tapez son chemin complet puis Entree.
  set /p FICHIER=Fichier : 
) else (
  set "FICHIER=%~1"
)
set "FICHIER=%FICHIER:"=%"
py src\pipeline.py --fichier "%FICHIER%"
if errorlevel 1 (
  echo.
  echo Une erreur est survenue : lisez le message ci-dessus.
  pause
  exit /b 1
)
start "" "%~dp0resultats"
echo.
echo Termine. Ouvrez resultats\prevision_plus_plus.xlsx dans Excel ou Power BI.
pause
