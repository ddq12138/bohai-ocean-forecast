"""
HTTP 服务层（FastAPI）

把本地的 agent 能力暴露成 REST + SSE 接口，用来回答 JD 里的
「后端开发与系统集成能力」——原来只有一个 PyQt 桌面端，没有任何服务化入口。

启动：
    uvicorn service.api:app --host 127.0.0.1 --port 8000

接口：
    GET  /health          健康检查：设备、模型数、是否有预报结果
    GET  /tools           列出全部工具 schema
    POST /chat            同步问答（可选择手写循环或 LangGraph 多 agent）
    GET  /chat/stream     流式问答（SSE）
    GET  /traces/latest   最近一次 trace 的汇总

说明
----
- 这是**单进程同步**实现：agent 调用本身是阻塞的，用 uvicorn 的多 worker 或
  上层队列解决并发；本文件不引入 Celery/Redis，保持可运行、可读。
- 不引入鉴权：这是内网/本机演示服务；上生产需要加 API Key 与限流。
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llm.client import LLMClient
from llm.config import LLMConfig
from llm.graph_agent import GraphAgent
from llm.memory import LongTermMemory
from llm.rag import build_default_index
from llm.tools import ForecastContext, ToolRegistry
from llm.tracing import Tracer, load_trace, summarize_trace

try:
    from model_runtime import ForecastRunner
except Exception:  # torch 缺失时服务仍可启动，只是不能跑模型
    ForecastRunner = None

app = FastAPI(title="BOHAI Forecast Agent API", version="1.0.0")

# 允许本地前端（Vite 默认 5173 / preview 4173）跨域访问。
# 生产环境应改为白名单域名。
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173", "http://127.0.0.1:5173",
        "http://localhost:4173", "http://127.0.0.1:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ---------------- 全局上下文（启动时惰性构建） ----------------
_STATE: Dict[str, Any] = {
    "ctx": None,
    "runner": None,
    "retriever": None,
    "memory": None,
    "loaded_at": None,
}

VAR_FILES = {
    "Sea Surface Temperature": "sea_surface_temperature_7x80x80.npy",
    "Sea Surface Salinity": "sea_surface_salinity_7x80x80.npy",
    "Sea Surface Density": "sea_surface_density_7x80x80.npy",
}


# ----------------------------------------------------------------------
def load_latest_results() -> Dict[str, np.ndarray]:
    """从 runs/forecast_*/ 里加载最近一次预报结果。"""
    runs = os.path.join(_ROOT, "runs")
    if not os.path.isdir(runs):
        return {}
    cands = sorted((d for d in os.listdir(runs) if d.startswith("forecast_")), reverse=True)
    for name in cands:
        d = os.path.join(runs, name)
        out = {}
        for var, fname in VAR_FILES.items():
            p = os.path.join(d, fname)
            if os.path.exists(p):
                try:
                    out[var] = np.load(p)
                except Exception:
                    pass
        if out:
            return out
    return {}


def ensure_context() -> ForecastContext:
    """惰性构建一次全局上下文。"""
    if _STATE["ctx"] is not None:
        return _STATE["ctx"]

    results = load_latest_results()
    runner = ForecastRunner() if ForecastRunner is not None else None
    retriever = build_default_index(os.path.join(_ROOT, "..", "PYQTUIv7"))
    memory = LongTermMemory(os.path.join(_ROOT, "runs", "memory", "memory.jsonl"))

    _STATE.update({
        "ctx": ForecastContext(results, regions=None, runner=runner,
                               on_results=lambda r: None),
        "runner": runner,
        "retriever": retriever,
        "memory": memory,
        "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return _STATE["ctx"]


# ----------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="自然语言问题")
    mode: str = Field("graph", description="graph（LangGraph 多 agent）或 loop（手写循环）")
    trace: bool = Field(True, description="是否落 trace")


class ChatResponse(BaseModel):
    answer: str
    steps: List[Dict[str, Any]] = Field(default_factory=list)
    rounds: int = 0
    elapsed_s: float = 0.0
    trace_file: Optional[str] = None


# ----------------------------------------------------------------------
@app.get("/health")
def health():
    ctx = ensure_context()
    st = {}
    if _STATE["runner"] is not None:
        try:
            st = _STATE["runner"].status()
        except Exception as e:  # noqa: BLE001
            st = {"error": str(e)}
    return {
        "status": "ok",
        "loaded_at": _STATE["loaded_at"],
        "has_results": bool(ctx.results),
        "variables": list(ctx.results.keys()),
        "memory_items": _STATE["memory"].size() if _STATE["memory"] else 0,
        "model": st,
    }


@app.get("/tools")
def tools():
    ctx = ensure_context()
    reg = ToolRegistry(ctx, retriever=_STATE["retriever"])
    return {"count": len(reg.schemas()),
            "tools": [s["function"] for s in reg.schemas()]}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    cfg = LLMConfig.from_env()
    if not cfg.is_configured():
        return ChatResponse(answer="未配置 DEEPSEEK_API_KEY，无法调用模型。")

    ctx = ensure_context()
    client = LLMClient(cfg)
    tracer = Tracer(run_name="api") if req.trace else None

    t0 = time.time()
    if req.mode == "loop":
        from llm.agent import ForecastAgent
        agent = ForecastAgent(client, ctx, retriever=_STATE["retriever"],
                              tracer=tracer, confirm=lambda n, a: True)
        r = agent.ask(req.question)
        answer, steps, rounds = r.answer, r.steps, r.rounds
        steps = [{"name": s.name, "arguments": s.arguments, "result": s.result} for s in steps]
    else:
        agent = GraphAgent(client, ctx, retriever=_STATE["retriever"],
                           memory=_STATE["memory"], tracer=tracer,
                           confirm=lambda n, a: True)
        out = agent.ask(req.question)
        answer, steps, rounds = out["answer"], out["steps"], out["rounds"]

    elapsed = round(time.time() - t0, 2)
    trace_file = os.path.basename(tracer.path) if tracer and tracer.path else None
    if tracer:
        tracer.close()
    return ChatResponse(answer=answer, steps=steps, rounds=rounds,
                        elapsed_s=elapsed, trace_file=trace_file)


@app.get("/chat/stream")
def chat_stream(question: str, mode: str = "loop"):
    """SSE 流式接口（手写循环支持增量；LangGraph 版一次性返回）。"""
    cfg = LLMConfig.from_env()

    def gen():
        if not cfg.is_configured():
            yield "data: " + json.dumps({"error": "未配置 DEEPSEEK_API_KEY"}, ensure_ascii=False) + "\n\n"
            return
        ctx = ensure_context()
        client = LLMClient(cfg)
        if mode == "loop":
            from llm.agent import ForecastAgent
            agent = ForecastAgent(client, ctx, retriever=_STATE["retriever"],
                                  confirm=lambda n, a: True)
            for chunk in _stream_loop(agent, question):
                yield "data: " + json.dumps({"delta": chunk}, ensure_ascii=False) + "\n\n"
        else:
            agent = GraphAgent(client, ctx, retriever=_STATE["retriever"],
                               memory=_STATE["memory"], confirm=lambda n, a: True)
            out = agent.ask(question)
            yield "data: " + json.dumps({"delta": out["answer"]}, ensure_ascii=False) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


def _stream_loop(agent, question: str):
    """把 ask_stream 的增量拉平成生成器（供 SSE 使用）。"""
    chunks: List[str] = []

    def on_delta(t: str):
        chunks.append(t)

    r = agent.ask_stream(question, on_delta=on_delta)
    for c in chunks:
        yield c
    if not chunks and r.answer:
        yield r.answer


@app.get("/traces/latest")
def traces_latest():
    d = os.path.join(_ROOT, "runs", "traces")
    if not os.path.isdir(d):
        return {"error": "还没有 trace"}
    files = sorted((f for f in os.listdir(d) if f.endswith(".jsonl")), reverse=True)
    if not files:
        return {"error": "还没有 trace"}
    path = os.path.join(d, files[0])
    return {"file": files[0], "summary": summarize_trace(load_trace(path))}


# ----------------------------------------------------------------------
# 托管前端静态文件（可选）
#
# 把 client-ts 的构建产物放到 service/static/ 后，FastAPI 会直接提供页面，
# 于是服务器**不需要安装 Node**，也不必开第二个端口：
#   浏览器访问 http://<host>:8000/ 即是前端，接口同源（无 CORS 问题）
#
# 构建方式（在 client-ts 目录）：
#   $env:VITE_API_BASE = "" ; pnpm build
# 然后执行本目录下的 copy_frontend.ps1（或手动复制 dist/* 到 service/static/）
# ----------------------------------------------------------------------
_STATIC_DIR = os.path.join(_HERE, "static")
if os.path.isdir(_STATIC_DIR):
    from fastapi.staticfiles import StaticFiles

    # 注意：必须在所有 API 路由之后 mount，否则会遮蔽 /health 等接口
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="frontend")
