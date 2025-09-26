@echo off
setlocal enabledelayedexpansion

rem === Base: carpeta donde está este .bat ===
set "APP_HOME=%~dp0"
set "APP_HOME=%APP_HOME:~0,-1%"

rem === Venv relativo ===
set "VENV=%APP_HOME%\venv"
set "PYTHON=%VENV%\Scripts\python.exe"

rem === Variables ===
set "PYTHONUNBUFFERED=1"
set "HOST=0.0.0.0"
set "PORT=8000"
set "LOG_LEVEL=info"

rem === Cambiar al directorio del proyecto ===
cd /d "%APP_HOME%"

rem === Arrancar uvicorn como módulo (evita depender de uvicorn.exe) ===
"%PYTHON%" -m uvicorn app.main:app ^
  --host %HOST% --port %PORT% ^
  --log-level %LOG_LEVEL%
