@echo off
rem Starts hub + game with keyboard control (no webcam use) for the Unity AR demo.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call Setup.bat --quiet
".venv\Scripts\python.exe" ar_demo.py
pause
