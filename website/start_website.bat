@echo off
rem Starts the MLEE Scan Lab website at http://localhost:8000
cd /d "%~dp0backend"
start "" http://localhost:8000
"%~dp0..\.venv\Scripts\python.exe" server.py
pause
