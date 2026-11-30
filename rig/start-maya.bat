@echo off
rem Browsers block ES modules + fetch on file:// so the rig needs a tiny local server.
cd /d "%~dp0"
where python >nul 2>nul && (start "Maya server" /min python -m http.server 8080) || (start "Maya server" /min npx --yes http-server -p 8080 -c-1)
timeout /t 2 >nul
start "" http://localhost:8080/index.html
