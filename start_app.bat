@echo off
rem Starts the UFC Fight Predictor. Double-click this file (or a desktop shortcut to it).
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo The .venv folder is missing: in this folder run  py -3.15 -m venv .venv  then  .venv\Scripts\pip install -r requirements.txt  and try again.
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
streamlit run app.py
pause
