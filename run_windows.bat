@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv || goto failed
)
".venv\Scripts\python.exe" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
echo Open http://127.0.0.1:5000 in your browser.
".venv\Scripts\python.exe" app.py
pause
exit /b
:failed
echo Setup failed. See README.md.
pause
