@echo off
rem Start the interactive camera-lens simulator (python -m lensapp) with the project venv.
cd /d "%~dp0python"
".venv\Scripts\python.exe" -m lensapp
if errorlevel 1 pause
