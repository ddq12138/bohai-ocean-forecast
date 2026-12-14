@echo off
chcp 936 >nul
title 渤海海洋环境智能预报系统

rem ============================================================
rem  启动 PyQt 桌面端主界面
rem  AI 分析面板需要 DeepSeek API Key
rem ============================================================

set "PATH=D:\Anaconda\Library\bin;D:\Anaconda\Scripts;D:\Anaconda;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONIOENCODING=utf-8"

if "%DEEPSEEK_API_KEY%"=="" set "DEEPSEEK_API_KEY="

cd /d "%~dp0"

if not exist "D:\Anaconda\python.exe" goto no_python

echo 正在启动界面...
"D:\Anaconda\python.exe" Main_test.py
goto end

:no_python
echo [错误] 未找到 D:\Anaconda\python.exe
pause
exit /b 1

:end
echo.
echo 程序已退出。
pause