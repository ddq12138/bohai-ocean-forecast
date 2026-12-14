@echo off
chcp 65001 >nul
title 渤海 Agent 控制台 · 前端

rem ============================================================
rem  一键启动前端开发服务器
rem
rem  使用项目自带的 Node 与 pnpm（tools\ 目录），
rem  不需要在系统里安装 Node.js / pnpm。
rem
rem  前提：后端已在 http://127.0.0.1:8000 运行
rem        （在 forecast_system 目录执行 启动服务.bat）
rem ============================================================

cd /d "%~dp0"

set "NODE=%~dp0..\tools\node\bin\node.exe"
set "PNPM=%~dp0..\tools\pnpm\bin\pnpm.cjs"

if not exist "%NODE%" (
    echo [错误] 未找到内置 Node：%NODE%
    echo.
    echo 解决办法（二选一）：
    echo   1. 确认 I:\game\tools\node\bin\node.exe 存在
    echo   2. 自己安装 Node.js 18+ 后，把 node 加入 PATH
    pause
    exit /b 1
)

if not exist "node_modules" (
    echo 检测到首次运行，正在安装依赖（约 1-2 分钟）...
    "%NODE%" "%PNPM%" install --registry https://registry.npmmirror.com
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络
        pause
        exit /b 1
    )
)

echo.
echo 开发服务器启动中，浏览器打开：http://localhost:5173
echo 关闭此窗口即停止服务。
echo.

"%NODE%" "%PNPM%" dev

echo.
echo 前端已退出。
pause
