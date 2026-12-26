@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m arena.bgi_launcher %*
if errorlevel 1 pause
