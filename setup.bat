@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 first.
  pause
  exit /b 1
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist .env copy .env.example .env
echo.
echo Setup finished. Open the file named .env in Notepad, paste your Gemini key after GEMINI_API_KEY=, save it, then double-click run.bat
pause
