@echo off
chcp 936 >nul
title 渤海海洋环境智能预报系统 v2.1

rem ============================================================
rem  启动 v2 界面（源自 2.0 的 Main.py，后端复用 forecast_system）
rem ============================================================

set "PATH=D:\Anaconda\Library\bin;D:\Anaconda\Scripts;D:\Anaconda;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONIOENCODING=utf-8"

if "%DEEPSEEK_API_KEY%"=="" set "DEEPSEEK_API_KEY="

cd /d "%~dp0"

if not exist "D:\Anaconda\python.exe" goto no_python

echo 正在启动 v2 界面...
"D:\Anaconda\python.exe" Main.py
goto end

:no_python
echo [错误] 未找到 D:\Anaconda\python.exe
pause
exit /b 1

:end
echo.
echo 程序已退出。
pause