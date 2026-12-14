@echo off
rem Builds dist\PhysicsSandbox.exe (one file, no Python needed to run it).
rem Run this on Windows, in a normal Command Prompt or by double-clicking. Needs Python 3.10 - 3.13 from
rem python.org (tick "Add python.exe to PATH" and "py launcher"). Python 3.11 is the most trouble-free.
rem   build_windows.bat           window-only app
rem   build_windows.bat console   same, plus a console window that shows errors (for troubleshooting)
setlocal
cd /d "%~dp0"

set "PY=py -3.11"
%PY% --version >nul 2>&1 || set "PY=py -3"
%PY% --version >nul 2>&1 || set "PY=python"
%PY% --version >nul 2>&1 || (echo Python was not found. Install it from https://www.python.org/downloads/ & goto :fail)

if /i "%~1"=="console" set "PS_CONSOLE=1"

echo === Creating a clean build environment (build_env) ===
if not exist build_env\Scripts\python.exe (%PY% -m venv build_env || goto :fail)
call build_env\Scripts\activate.bat || goto :fail

echo === Installing the app's packages and PyInstaller ===
python -m pip install --upgrade pip || goto :fail
python -m pip install -r requirements.txt pyinstaller || goto :fail

echo === Building ===
python -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging\physics_sandbox.spec || goto :fail

echo.
echo Done:  %CD%\dist\PhysicsSandbox.exe
echo Copy that single file anywhere; it runs without Python. (First start takes a few seconds: it unpacks itself.)
exit /b 0

:fail
echo.
echo BUILD FAILED - see the messages above.
exit /b 1
