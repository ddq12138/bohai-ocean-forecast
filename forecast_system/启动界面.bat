@echo off
chcp 65001 >nul
title 渤海海洋环境智能预报系统

rem ============================================================
rem  一键启动脚本
rem  1) 修正 Anaconda 的 DLL 搜索路径（否则 numpy/ssl 会报缺 DLL）
rem  2) 绕过 Anaconda MKL 与 PyTorch OpenMP 的冲突
rem  3) 启动主界面
rem
rem  【AI 分析面板】需要 DeepSeek API Key，填在下面这一行引号里；
rem  或者事先设置好系统环境变量 DEEPSEEK_API_KEY。
rem ============================================================

set "PATH=D:\Anaconda\Library\bin;D:\Anaconda\Scripts;D:\Anaconda;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONIOENCODING=utf-8"

if "%DEEPSEEK_API_KEY%"=="" (
    set "DEEPSEEK_API_KEY="
)

cd /d "%~dp0"

if not exist "D:\Anaconda\python.exe" (
    echo [错误] 未找到 D:\Anaconda\python.exe，请修改本脚本里的 Python 路径
    pause
    exit /b 1
)

echo 正在启动界面...
"D:\Anaconda\python.exe" Main_test.py

echo.
echo 程序已退出。
pause
