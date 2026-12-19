@echo off
cd /d "%~dp0"
set PY=python
if exist "D:\ai-ml-projects\.venv\Scripts\python.exe" set PY="D:\ai-ml-projects\.venv\Scripts\python.exe"
start "" http://127.0.0.1:8000
%PY% -m uvicorn app.server:app --port 8000
