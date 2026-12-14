@echo off
chcp 65001 >nul
title 渤海海洋预报 · Agent 后端服务

rem ============================================================
rem  一键启动 FastAPI 后端（端口 8000）
rem
rem  【AI 功能】需要 DeepSeek API Key，填在下面的引号里
rem  或事先设置系统环境变量 DEEPSEEK_API_KEY
rem ============================================================

cd /d "%~dp0"

rem ---- Anaconda 的 DLL 路径（不设置会报 numpy/ssl 缺 DLL）----
set "PATH=D:\Anaconda\Library\bin;D:\Anaconda\Scripts;D:\Anaconda;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONIOENCODING=utf-8"

if "%DEEPSEEK_API_KEY%"=="" (
    set "DEEPSEEK_API_KEY="
)

if not exist "D:\Anaconda\python.exe" (
    echo [错误] 未找到 D:\Anaconda\python.exe
    pause
    exit /b 1
)

echo 启动后端：http://127.0.0.1:8000
echo 接口文档：http://127.0.0.1:8000/docs
echo 关闭此窗口即停止服务。
echo.

"D:\Anaconda\python.exe" -m uvicorn service.api:app --host 127.0.0.1 --port 8000

echo.
echo 后端已退出。
pause
