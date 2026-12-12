@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Please run setup.bat first.
  pause
  exit /b 1
)
if exist "%USERPROFILE%\.streamlit\credentials.toml" goto start
mkdir "%USERPROFILE%\.streamlit" 2>nul
echo [general]> "%USERPROFILE%\.streamlit\credentials.toml"
echo email = "">> "%USERPROFILE%\.streamlit\credentials.toml"
:start
call .venv\Scripts\activate
streamlit run app.py
