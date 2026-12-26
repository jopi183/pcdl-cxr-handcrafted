@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -m venv .venv
if not errorlevel 1 goto install
python -c "import sys; assert sys.version_info[:2] == (3,12)" || goto fail
python -m venv .venv || goto fail
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
echo Installation complete. Open run.bat to start CXR Studio.
pause
exit /b 0
:fail
echo Setup failed. Check Python 3.12 x64 and your internet connection.
pause
exit /b 1
