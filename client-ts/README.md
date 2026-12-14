# 渤海 Agent 控制台 · TypeScript 客户端

React 18 + TypeScript + Vite 前端，对接 `forecast_system/service/api.py`（FastAPI）。

## 它做了什么

| 功能 | 说明 |
|---|---|
| 后端健康面板 | 推理设备、可用模型数、是否有预报结果、长期记忆条数，每 30 秒自动刷新 |
| 工具目录 | 拉取 12 个工具的 schema，支持搜索；点一下自动填入提问模板 |
| 对话 | 支持**流式**（SSE）与**非流式**两种模式，Enter 发送 / Shift+Enter 换行 |
| 编排切换 | `手写循环`（快、5s 级）与 `LangGraph 多 Agent`（准、10s 级） |
| 工具时间线 | 每条回答可展开，看每一步调了哪个工具、参数、返回 |
| Trace 面板 | 每轮结束后自动拉 `/traces/latest`，展示 span 数、工具/LLM 耗时 |
| 停止生成 | 流式下可中断（AbortController） |
| 错误处理 | 统一 `ApiError`（含 HTTP 状态码与后端 detail），GET 带指数退避重试 |

## 目录结构

```
client-ts/
├── index.html
├── package.json
├── pnpm-workspace.yaml     # pnpm 10 的构建设置（允许 esbuild postinstall）
├── tsconfig.json           # strict 模式
├── vite.config.ts          # /api → 127.0.0.1:8000 代理
├── .env.example
└── src/
    ├── main.tsx
    ├── App.tsx             # 布局与状态编排
    ├── styles.css          # 深色海洋主题（与 PyQt 端同一套配色）
    ├── api/
    │   ├── types.ts        # 与后端 pydantic 模型一一对应
    │   ├── client.ts       # fetch 封装 + SSE 解析 + 重试 + AbortSignal
    │   └── useChat.ts      # 会话状态机（消息 / 忙碌 / 流式 / 停止）
    ├── components/
    │   ├── HealthBar.tsx
    │   ├── ToolCatalog.tsx
    │   ├── MessageList.tsx
    │   ├── MessageBubble.tsx
    │   ├── ToolTimeline.tsx
    │   ├── TracePanel.tsx
    │   ├── Composer.tsx
    │   └── Markdown.tsx    # 先转义再替换，天然防 XSS
    └── lib/
        └── markdown.ts
```

## 跑起来

### 方式 A：双击 bat（推荐，不用装 Node）

前提：项目里已有 `I:\game\tools\node` 与 `I:\game\tools\pnpm`（内置运行时，约 110 MB）。

```
1. 双击 forecast_system\启动服务.bat      → 后端起在 8000
2. 双击 client-ts\启动前端.bat            → 前端起在 5173
3. 浏览器打开 http://localhost:5173
```

首次运行 `启动前端.bat` 会自动 `pnpm install`（约 1–2 分钟）。

> 如果你的机器上 `tools\` 目录被删掉了，任选其一恢复：
> - 手动安装 Node.js 18+ 并加入 PATH，然后 `npm i -g pnpm`；
> - 或把任意一份 Node 便携版放到 `I:\game\tools\node`、pnpm 放到 `I:\game\tools\pnpm`。

### 方式 B：命令行（已装 Node/pnpm 时）

```powershell
cd I:\game\client-ts
pnpm install
pnpm dev
```

### 生产构建

```powershell
pnpm build      # tsc --noEmit && vite build
pnpm preview    # 预览 dist
```

## 常见问题（都是实际踩过的）

### `pnpm : 无法将"pnpm"项识别为 cmdlet`

系统里没装 Node/pnpm。**用 `启动前端.bat`**，它用的是 `I:\game\tools` 里的内置运行时。

如果一定要在命令行里用：

```powershell
$env:PATH = "I:\game\tools\node\bin;" + $env:PATH
& "I:\game\tools\node\bin\node.exe" "I:\game\tools\pnpm\bin\pnpm.cjs" dev
```

### 双击 bat 出现一堆 `不是内部或外部命令`

两个原因（都已修好，你改 bat 时要注意）：

| 原因 | 表现 | 正确做法 |
|---|---|---|
| **编码不是 GBK** | 中文变乱码，整行命令被拆碎 | 用 ANSI/GBK 保存，不要 UTF-8 |
| **换行不是 CRLF** | 命令被从中间截断 | 必须 CRLF |

> 中文 Windows 的 cmd 按 936 代码页解析 .bat，UTF-8 的中文注释会把整个文件撑坏。

### 浏览器打不开 `http://127.0.0.1:5173`

Vite 默认可能只绑 IPv6（`::1`）。本项目已在 `vite.config.ts` 显式绑定 `127.0.0.1`，
所以 `localhost` 与 `127.0.0.1` 都能访问。

### `'node' 不是内部或外部命令`（pnpm 内部报）

`pnpm` 执行 `vite` 时需要 `node` 在 PATH 上。bat 里已加：

```bat
set "PATH=%~dp0..\tools\node\bin;%PATH%"
```

### 前端能开，但 `/api/*` 返回 502

后端没起或端口不对。先确认 http://127.0.0.1:8000/health 可访问。

## 已验证

| 项 | 结果 |
|---|---|
| `pnpm build`（含 `tsc --noEmit`） | ✅ 通过，42 模块，dist JS 155.65 kB（gzip 50.87 kB） |
| `GET /health` | ✅ 返回 65 个模型、3 个变量、`data_ready: true` |
| `GET /tools` | ✅ 12 个工具 |
| `POST /chat` | ✅ 3 轮、4.37s、4 次工具调用、返回 trace 文件名 |
| `GET /traces/latest` | ✅ span=8 / 工具=4 / LLM=3 |
| `GET /chat/stream` | ✅ SSE 61 个分片，`data: {"delta": "..."}` 格式正确 |
| CORS 预检 | ✅ `OPTIONS /health` 返回 200，`Access-Control-Allow-Origin: http://localhost:5173` |

## 几个实现细节（面试可讲）

1. **SSE 用 fetch + ReadableStream 手写解析**，不用 `EventSource`
   —— 因为 `EventSource` 不支持自定义头、拿不到 HTTP 错误体，也没法用 AbortSignal 中断。
2. **GET 重试、POST 不重试**
   —— 生成类请求重试会重复计费，所以 `postChat` 的 retries 设为 0。
3. **Markdown 先转义再替换**
   —— 模型输出是不可信内容，先 `escapeHtml` 再生成 `<strong>/<code>`，避免 XSS。
4. **流式与非流式共用一套消息状态机**
   —— `useChat` 对两种模式只暴露 `send/stop/clear`，组件不感知差异。

## 已知限制

- 没有做鉴权：这是内网演示客户端，后端也未加 API Key；
- 没有持久化对话（刷新即丢）；
- Trace 面板只显示最近一次，没有历史列表；
- 大屏优先，窄屏（<900px）会把侧栏隐藏。
