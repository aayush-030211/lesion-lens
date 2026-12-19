@echo off
REM lesion-lens launcher for Windows - starts full stack on one URL

cd /d "%~dp0"

echo 🚀 Starting Lesion Lens full stack...

REM Check if model exists, run smoke if not
if not exist "backend\checkpoints\best.pt" if not exist "backend\checkpoints\smoke.pt" (
    echo 📦 No checkpoint found — running smoke test (2-epoch synthetic)...
    call make smoke
)

REM Start backend in background
echo 🔧 Starting API on :8000...
start "Lesion Lens API" /min cmd /c "make serve > nul 2>&1"

REM Wait for API to be ready
echo ⏳ Waiting for API...
:waitloop
curl -s http://localhost:8000/health | findstr /r "\"status\"" >nul
if %errorlevel% equ 0 (
    echo ✅ API ready
    goto :start_frontend
)
timeout /t 1 /nobreak >nul
goto :waitloop

:start_frontend
echo.
echo ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
echo 🎯 MASTER URL: http://localhost:5173
echo ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
echo.

REM Start frontend (blocks, proxies /api to :8000)
echo 🌐 Starting Frontend on :5173 (proxies /api ^> :8000)...
call make web