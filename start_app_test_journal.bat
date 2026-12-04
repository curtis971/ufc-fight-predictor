@echo off
rem Starts the UFC Fight Predictor with a throwaway TEST journal, so practice
rem predictions never go into your real journal (data\predictions.csv).
cd /d "%~dp0"
echo.
echo ==============================================================================
echo.
echo     TEST MODE: predictions go to test-journal.csv, not your real journal
echo.
echo     (%USERPROFILE%\Documents\UFC test journal\test-journal.csv)
echo.
echo ==============================================================================
echo.
if not exist ".venv\Scripts\activate.bat" (
    echo The .venv folder is missing: in this folder run  py -3.15 -m venv .venv  then  .venv\Scripts\pip install -r requirements.txt  and try again.
    pause
    exit /b 1
)
if not exist "%USERPROFILE%\Documents\UFC test journal" mkdir "%USERPROFILE%\Documents\UFC test journal"
set "UFC_JOURNAL_PATH=%USERPROFILE%\Documents\UFC test journal\test-journal.csv"
call ".venv\Scripts\activate.bat"
streamlit run app.py
pause
