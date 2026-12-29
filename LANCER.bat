@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CMC Intelligent Assistant

echo ==============================
echo    CMC Intelligent Assistant
echo ==============================
echo    0 = Modele local  (Ollama, sans internet apres installation)
echo    1 = Modele en ligne (Groq, internet obligatoire)
echo.
:menu
set "CHOIX="
set /p "CHOIX=Votre choix (0 ou 1) : "
if "%CHOIX%"=="0" goto local
if "%CHOIX%"=="1" goto online
echo Tapez 0 ou 1.
goto menu

:local
set "CMC_MODE=ollama"
set "MODELE=qwen2.5:3b-instruct-q4_K_M"
where ollama >nul 2>&1
if errorlevel 1 (
  echo Ollama est introuvable. Installez-le depuis https://ollama.com puis relancez.
  goto fin
)
ollama list >nul 2>&1
if errorlevel 1 (
  echo Ollama ne repond pas. Ouvrez l application Ollama puis relancez.
  goto fin
)
ollama list | findstr /c:"%MODELE%" >nul
if errorlevel 1 (
  echo Telechargement du modele, environ 2 Go, une seule fois...
  ollama pull %MODELE%
  if errorlevel 1 goto fin
)
goto installer

:online
set "CMC_MODE=groq"
if not "%GROQ_API_KEY%"=="" goto installer
echo.
echo Cle Groq absente. Creez une cle gratuite sur https://console.groq.com
set /p "GROQ_API_KEY=Collez votre cle ici : "
if "%GROQ_API_KEY%"=="" goto fin
setx GROQ_API_KEY "%GROQ_API_KEY%" >nul

:installer
if exist ".venv\installe.ok" goto lancer
set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if "%PY%"=="" (
  echo Python 3.12 est introuvable.
  echo Installez-le : https://www.python.org/downloads/release/python-3120/
  goto fin
)
echo Premiere installation, quelques minutes...
if exist ".venv" rmdir /s /q ".venv"
%PY% -m venv .venv
if errorlevel 1 goto echec
".venv\Scripts\python.exe" -m pip install --upgrade pip
rem Torch en version CPU : beaucoup plus leger que la version GPU
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto echec
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto echec
echo ok> ".venv\installe.ok"

:lancer
echo Verification de l index des documents...
".venv\Scripts\python.exe" scripts\index_documents.py
echo.
echo Demarrage en mode %CMC_MODE%. Fermez cette fenetre pour arreter.
".venv\Scripts\python.exe" -m streamlit run app.py
goto fin

:echec
echo L installation a echoue. Verifiez la connexion internet puis relancez.

:fin
pause
