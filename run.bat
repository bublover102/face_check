@echo off
setlocal
set PYTHON_EXE=C:\Users\38900\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe
if exist "%PYTHON_EXE%" (
  "%PYTHON_EXE%" app.py
) else (
  py app.py
)
