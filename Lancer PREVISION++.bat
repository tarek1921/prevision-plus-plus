@echo off
chcp 65001 >nul
title PREVISION++
cd /d "%~dp0"
echo ============================================
echo   PREVISION++  -  Prevision de la demande
echo ============================================
echo.
py --version >nul 2>&1
if errorlevel 1 goto pas_python
py -c "import streamlit, statsmodels, sklearn, openpyxl, altair" >nul 2>&1
if errorlevel 1 goto installer
goto lancer

:installer
echo Premiere utilisation : installation des composants, patientez quelques minutes...
py -m pip install -r requirements.txt
if errorlevel 1 goto erreur

:lancer
echo L application s ouvre dans votre navigateur : http://localhost:8501
echo Laissez cette fenetre ouverte pendant l utilisation. Fermez-la pour quitter.
echo.
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
py -m streamlit run app.py --server.headless true --server.port 8501
goto fin

:pas_python
echo Python est introuvable. Installez-le depuis python.org en cochant "Add python.exe to PATH".
goto fin

:erreur
echo L installation a echoue : verifiez votre connexion Internet puis relancez.

:fin
pause
