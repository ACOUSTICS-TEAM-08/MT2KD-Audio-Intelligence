@echo off
title MT2KD Multimodal Audio Intelligence Web Studio
cd /d "%~dp0"

echo ====================================================================
echo   Starting MT2KD Audio Intelligence Web Studio
echo ====================================================================
echo.
set PYTHON_EXEC=python
where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    if exist "%LOCALAPPDATA%\Programs\Python\Python313\python.exe" (
        set PYTHON_EXEC="%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    ) else (
        set PYTHON_EXEC=py -3.13
    )
)

echo Using Python: %PYTHON_EXEC%
echo [1/2] Checking and installing Python dependencies...
%PYTHON_EXEC% -m pip install -q -r requirements.txt
echo.
echo [2/2] Launching server at http://localhost:8000 ...
echo.
echo Open http://localhost:8000 in your browser to test the website!
echo Press Ctrl+C in this window anytime to stop the server.
echo ====================================================================
echo.

%PYTHON_EXEC% server.py

pause
