@echo off
chcp 936 >nul
title Voice Changer Server (变声) - 14101
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set PYTHONIOENCODING=gb18030

echo ============================================================
echo   变声 - 本地 RVC v2 变声服务
echo ============================================================
echo.
echo   Web UI      http://127.0.0.1:14101/
echo   API 文档    http://127.0.0.1:14101/docs
echo.
echo   浏览器会自动打开；关掉这个黑窗口 = 关掉服务
echo.
"%PY%" "%~dp0server\app.py" --port 14101 --open
echo.
echo 服务已退出。
pause
