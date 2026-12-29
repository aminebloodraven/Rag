@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo L environnement n existe pas encore. Lancez d abord INSTALLER.bat
  pause
  exit /b 1
)
if "%GROQ_API_KEY%"=="" echo ATTENTION : la variable GROQ_API_KEY est absente. Le chatbot ne pourra pas repondre (voir README, section 2).
echo Verification de l index des documents...
".venv\Scripts\python.exe" scripts\index_documents.py
echo.
echo Demarrage de l assistant. Fermez cette fenetre pour l arreter.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
