# 构建前端并复制到后端静态目录，使 FastAPI 能直接托管页面
#
# 用法（在 client-ts 目录下运行）：
#   powershell -ExecutionPolicy Bypass -File copy_frontend.ps1
#
# 效果：service/static/ 出现前端构建产物，启动 uvicorn 后访问
#       http://<host>:8000/ 即为前端页面，接口同源、不需要 Node、不需要 CORS。

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$clientDir = Join-Path $here '..\client-ts'
$staticDir = Join-Path $here 'service\static'
$distDir = Join-Path $clientDir 'dist'

Write-Host '[1/3] 清理旧产物...'
if (Test-Path $distDir) { Remove-Item $distDir -Recurse -Force }
if (Test-Path $staticDir) { Remove-Item $staticDir -Recurse -Force }

Write-Host '[2/3] 构建前端（VITE_API_BASE 置空 => 同源请求）...'
$env:VITE_API_BASE = ''
Push-Location $clientDir
try {
    $node = Join-Path $here '..\tools\node\bin\node.exe'
    $pnpm = Join-Path $here '..\tools\pnpm\bin\pnpm.cjs'
    if ((Test-Path $node) -and (Test-Path $pnpm)) {
        & $node $pnpm build
    } else {
        & pnpm build
    }
    if ($LASTEXITCODE -ne 0) { throw "构建失败（退出码 $LASTEXITCODE）" }
} finally {
    Pop-Location
}

Write-Host '[3/3] 复制到 service/static ...'
New-Item -ItemType Directory -Force -Path $staticDir | Out-Null
Copy-Item (Join-Path $distDir '*') $staticDir -Recurse -Force

$size = (Get-ChildItem $staticDir -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("完成：{0:N1} KB 已复制到 {1}" -f ($size / 1KB), $staticDir)
Write-Host '启动后端后访问 http://<host>:8000/ 即可看到前端。'
