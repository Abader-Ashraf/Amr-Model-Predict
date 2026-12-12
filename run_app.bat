@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First run: creating the environment and installing libraries, please wait...
  python -m venv .venv
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
python verify_model.py
if errorlevel 1 (
  echo.
  echo Verification FAILED - fix the problem above before running the app.
  pause
  exit /b 1
)
python -m streamlit run app.py
pause
