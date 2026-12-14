"""
轻量 span 追踪（Tracing）

目标：任何一次 agent 运行都能被完整回放 —— 它调了哪些工具、每个工具花了多久、
返回多大、LLM 每轮消耗多少 token、失败在哪一步。

设计取舍
--------
- 不引入 OpenTelemetry/Langfuse 这类重依赖：本项目是桌面端，落 JSONL 文件即可；
- 一行一个 span，追加写入，崩溃也不丢已写内容；
- 可关闭（tracer=None 时代码路径退化为 no-op，零开销）。

用法
----
    tracer = Tracer(run_name="weekly_report")
    with tracer.span("tool", "predict_regions", regions="0_8") as extra:
        out = runner.run(...)
        extra["result_size"] = len(out)
    tracer.close()
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Optional


class Tracer:
    """把一次运行的 span 追加写到 JSONL。"""

    def __init__(self, out_dir: str = "runs/traces", run_name: str = "run",
                 enabled: bool = True, echo: bool = False):
        self.enabled = enabled
        self.echo = echo
        self.run_id = uuid.uuid4().hex[:12]
        self.out_dir = out_dir
        self._fh = None
        self._t0 = time.perf_counter()
        self.path: Optional[str] = None

        if not enabled:
            return
        try:
            os.makedirs(out_dir, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_name)[:40]
            self.path = os.path.join(out_dir, f"{stamp}_{safe}_{self.run_id}.jsonl")
            self._fh = open(self.path, "a", encoding="utf-8")
            self.event("run_start", run_name=run_name)
        except OSError:
            # 落盘失败不应影响主流程
            self.enabled = False
            self._fh = None

    # ------------------------------------------------------------------
    def _write(self, record: dict) -> None:
        record.setdefault("ts", datetime.now().isoformat(timespec="milliseconds"))
        record.setdefault("run_id", self.run_id)
        record["elapsed_ms"] = round((time.perf_counter() - self._t0) * 1000, 1)
        line = json.dumps(record, ensure_ascii=False, default=str)
        if self._fh:
            try:
                self._fh.write(line + "\n")
                self._fh.flush()
            except OSError:
                pass
        if self.echo:
            print(line)

    # ------------------------------------------------------------------
    def event(self, kind: str, **fields) -> None:
        """记录一个瞬时事件（没有持续时间）。"""
        if not self.enabled:
            return
        self._write({"type": "event", "kind": kind, **fields})

    @contextmanager
    def span(self, kind: str, name: str, **fields):
        """
        记录一个有持续时间的操作。

        yield 一个可变 dict，写入方可以在其中补充信息，
        退出时会被合并进记录（如 result_size、status）。
        """
        if not self.enabled:
            yield {}
            return

        span_id = uuid.uuid4().hex[:8]
        t0 = time.perf_counter()
        record = {"type": "span", "span_id": span_id, "kind": kind, "name": name, **fields}
        extra: dict = {}
        status = "ok"
        try:
            yield extra
        except Exception as e:  # noqa: BLE001
            status = "error"
            extra.setdefault("error", f"{type(e).__name__}: {e}")
            raise
        finally:
            record["status"] = status
            record["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            record.update(extra)
            self._write(record)

    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._fh:
            self.event("run_end")
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def load_trace(path: str) -> list:
    """读取一条 trace 文件，返回记录列表（便于写分析脚本）。"""
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def summarize_trace(records: list) -> dict:
    """把一条 trace 汇总成可读统计。"""
    spans = [r for r in records if r.get("type") == "span"]
    tools = [s for s in spans if s.get("kind") == "tool"]
    llms = [s for s in spans if s.get("kind") == "llm"]
    return {
        "spans": len(spans),
        "tool_calls": len(tools),
        "llm_calls": len(llms),
        "tool_ms": round(sum(s.get("duration_ms", 0) for s in tools), 1),
        "llm_ms": round(sum(s.get("duration_ms", 0) for s in llms), 1),
        "errors": [s for s in spans if s.get("status") == "error"],
        "tools_used": [s.get("name") for s in tools],
    }
