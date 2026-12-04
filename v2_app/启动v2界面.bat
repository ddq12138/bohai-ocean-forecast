@echo off
chcp 65001 >nul
title 渤海海洋环境智能预报系统 v2.1（2.0 界面 + AI）

rem ============================================================
rem  启动 v2 界面（源自 2.0 的 Main.py，后端复用 forecast_system）
rem
rem  【AI 分析面板】需要 DeepSeek API Key
rem  在这里填，或事先设置系统环境变量 DEEPSEEK_API_KEY
rem ============================================================

set "PATH=D:\Anaconda\Library\bin;D:\Anaconda\Scripts;D:\Anaconda;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONIOENCODING=utf-8"

if "%DEEPSEEK_API_KEY%"=="" (
    set "DEEPSEEK_API_KEY="
)

cd /d "%~dp0"

if not exist "D:\Anaconda\python.exe" (
    echo [错误] 未找到 D:\Anaconda\python.exe
    pause
    exit /b 1
)

echo 正在启动 v2 界面...
"D:\Anaconda\python.exe" Main.py

echo.
echo 程序已退出。
pause
