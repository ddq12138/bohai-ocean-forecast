@echo off
chcp 936 >nul
title 渤海 Agent 控制台 - 前端

rem ============================================================
rem  一键启动前端开发服务器
rem  使用项目自带 Node 与 pnpm（tools 目录），无需系统安装
rem  前提：后端已在 http://127.0.0.1:8000 运行
rem ============================================================

cd /d "%~dp0"

set "TOOLS=%~dp0..\tools"
set "NODE=%TOOLS%\node\bin\node.exe"
set "PNPM=%TOOLS%\pnpm\bin\pnpm.cjs"

if not exist "%NODE%" goto no_node

rem 关键：pnpm 执行 vite 时需要 node 在 PATH 上，否则报「'node' 不是内部或外部命令」
set "PATH=%TOOLS%\node\bin;%PATH%"

if not exist "node_modules" (
    echo 首次运行，正在安装依赖，约 1-2 分钟...
    "%NODE%" "%PNPM%" install --registry https://registry.npmmirror.com
    if errorlevel 1 goto install_fail
)

echo.
echo 开发服务器启动中，浏览器打开 http://localhost:5173
echo 关闭本窗口即停止服务。
echo.
"%NODE%" "%PNPM%" dev
goto end

:no_node
echo [错误] 未找到内置 Node: %NODE%
echo 请确认 I:\game\tools\node\bin\node.exe 存在
pause
exit /b 1

:install_fail
echo [错误] 依赖安装失败，请检查网络
pause
exit /b 1

:end
echo.
echo 前端已退出。
pause