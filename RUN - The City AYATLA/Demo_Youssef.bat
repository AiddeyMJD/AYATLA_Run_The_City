@echo off
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -B -m unittest test_hub test_dollar1 || goto fail
"%PY%" -B action_recognizer.py --mode demo-skeleton || goto fail
"%PY%" -B action_recognizer.py --mode demo-object || goto fail
pause
exit /b 0
:fail
echo Demo failed. Check the messages above.
pause
exit /b 1
