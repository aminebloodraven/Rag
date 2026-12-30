@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Le projet exige Python 3.12 (chromadb et onnxruntime ne sont pas disponibles pour 3.13 ni 3.15).
set PY=
py -3.12 --version >nul 2>&1 && set PY=py -3.12
if "%PY%"=="" (
  echo Python 3.12 est introuvable.
  echo Installez Python 3.12 depuis https://www.python.org/downloads/release/python-3120/
  echo Cochez "Add python.exe to PATH", puis relancez INSTALLER.bat.
  if not "%1"=="auto" pause
  exit /b 1
)
echo Creation de l environnement avec Python 3.12, quelques minutes...
if exist ".venv" rmdir /s /q ".venv"
%PY% -m venv .venv || goto echec
".venv\Scripts\python.exe" -m pip install --upgrade pip
rem Torch en version CPU : beaucoup plus leger que la version GPU
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || goto echec
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto echec
echo ok> ".venv\installe.ok"
echo Installation terminee.
if not "%1"=="auto" pause
exit /b 0
:echec
echo L installation a echoue. Verifiez la connexion internet puis relancez.
if not "%1"=="auto" pause
exit /b 1
