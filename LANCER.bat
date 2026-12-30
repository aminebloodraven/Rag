@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Installation automatique, seulement la premiere fois
if not exist ".venv\installe.ok" call INSTALLER.bat auto
if not exist ".venv\installe.ok" (
  pause
  exit /b 1
)
echo.
echo   0 = modele LOCAL (Ollama, gratuit, hors ligne)
echo   1 = API en ligne (votre cle : Groq, OpenAI, Claude, Gemini, ...)
echo.
set CMC_MODE=0
set /p CMC_MODE=Votre choix [0/1], Entree = 0 : 
if not "%CMC_MODE%"=="1" set CMC_MODE=0
echo Verification de l index des documents...
".venv\Scripts\python.exe" scripts\index_documents.py
echo.
echo Demarrage de l assistant. Fermez cette fenetre pour l arreter.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
