@echo off
chcp 936 >nul
title 渤海海洋预报 - Agent 后端服务

rem ============================================================
rem  一键启动 FastAPI 后端（端口 8000）
rem  AI 功能需要 DeepSeek API Key：
rem  在下面引号里填写，或事先设置系统环境变量 DEEPSEEK_API_KEY
rem ============================================================

cd /d "%~dp0"

set "PATH=D:\Anaconda\Library\bin;D:\Anaconda\Scripts;D:\Anaconda;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONIOENCODING=utf-8"

if "%DEEPSEEK_API_KEY%"=="" set "DEEPSEEK_API_KEY="

if not exist "D:\Anaconda\python.exe" goto no_python

echo 后端启动中...
echo 接口地址 http://127.0.0.1:8000
echo 接口文档 http://127.0.0.1:8000/docs
echo 关闭本窗口即停止服务。
echo.
"D:\Anaconda\python.exe" -m uvicorn service.api:app --host 127.0.0.1 --port 8000
goto end

:no_python
echo [错误] 未找到 D:\Anaconda\python.exe
pause
exit /b 1

:end
echo.
echo 后端已退出。
pause