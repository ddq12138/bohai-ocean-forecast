"""
LangGraph 版多 Agent 编排

为什么要再实现一遍
------------------
项目原来有一个手写的 agent 循环（`agent.py`）。这里用 **LangGraph** 重写同一套能力，
目的有两个：

1. 对齐招聘要求里的「熟悉 LangGraph 等框架，有真实业务场景的 Agent 开发经验」；
2. 做一个可对比的 A/B —— 手写循环 vs 图编排，各自在延迟、可控性、可扩展性上的差异
   能说清楚，比只会调框架更有说服力。

多 Agent 结构
-------------
    recall（记忆 + RAG 召回）
        ↓
    supervisor（决定下一步做什么）
        ├─ data_agent   → 数据查询类工具（序列/统计/排名/异常/相关）
        ├─ model_agent  → 模型类工具（状态查询 / 触发真实推理）
        ├─ analyst      → 不带工具，只做解释与结论
        └─ finish       → 终止
    三个 agent 执行完都回到 supervisor，直到它选择 finish。

每个 agent 都有**独立的工具子集**，这就是"多 Agent 分工"的实质：
把一个大工具集按职责切开，降低模型的工具选择难度。

与手写循环的区别
----------------
- 手写版：一轮 LLM → 一批工具 → 再一轮，工具全集暴露给模型；
- 本版：supervisor 先选角色，角色只看到自己的工具子集，
  理论上能降低误调率（这正是 eval 里 precision 偏低的原因）。
"""

from __future__ import annotations

import json
import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .client import LLMClient
from .memory import LongTermMemory, ShortTermMemory
from .prompts import SYSTEM_PROMPT
from .tracing import Tracer
from .tools import ForecastContext, ToolRegistry

DATA_TOOLS = [
    "list_variables", "basin_series", "region_series", "spatial_stats",
    "top_regions", "compare_days", "forecast_summary", "find_anomalies",
    "variable_correlation", "retrieve_cases",
]
MODEL_TOOLS = ["model_status", "predict_regions"]


class GraphState(TypedDict, total=False):
    """图的状态。messages / steps 用 operator.add 做累加。"""

    question: str
    messages: Annotated[List[dict], operator.add]
    steps: Annotated[List[dict], operator.add]
    route: str
    hops: int
    answer: str
    memory_hits: List[str]
    error: str


ROUTER_PROMPT = """你是一个调度器，负责决定下一步由哪个角色处理。

可选角色：
- data：查询预报数据的数值（序列、统计、排名、异常、相关性、历史误差）
- model：查询模型状态，或触发一次真实的模型推理
- analysis：不再取数，基于已获得的结果做解释与结论
- finish：结束

规则：
1. **只要已有数据足以回答用户问题，立刻选 analysis**，不要追求"更多数据"；
2. 问题涉及"异常/偏离/偏高偏低"时，应由 data 调用 find_anomalies；
3. 同一个工具不要重复调用；
4. 用户明确要求"跑模型/重新预测"才选 model；
5. analysis 已经给出结论就选 finish。

只输出一个词：data / model / analysis / finish"""


# 给每个角色的额外约束，降低工具误选率
ROLE_HINTS = {
    "data": "你现在只负责取数。若问题涉及异常/偏离/偏高偏低，必须用 find_anomalies；"
            "若问总体趋势用 basin_series；问某区域用 region_series；问某天全场面貌用 spatial_stats 或 top_regions。"
            "一次最多调 2 个工具，够用就停。",
    "model": "你现在只负责模型状态与推理。用户没明确要求跑模型时，只调 model_status。",
}


class GraphAgent:
    """
    LangGraph 多 Agent 分析器。

    参数与 ForecastAgent 保持一致，便于直接替换与对比。
    """

    def __init__(self, client: LLMClient, ctx: ForecastContext,
                 retriever=None, memory: Optional[LongTermMemory] = None,
                 max_hops: int = 6, tracer: Optional[Tracer] = None,
                 confirm=None, enabled_tools=None):
        self.client = client
        self.ctx = ctx
        self.retriever = retriever
        self.memory = memory
        self.max_hops = max_hops
        self.tracer = tracer
        self.short_memory = ShortTermMemory(budget_tokens=6000)
        self.confirm = confirm
        self.registry = ToolRegistry(ctx, retriever=retriever,
                                     enabled=enabled_tools, confirm=confirm,
                                     tracer=tracer)
        self.graph = self._build()

    # ------------------------------------------------------------------
    # 节点
    # ------------------------------------------------------------------
    def _recall(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        hits: List[str] = []

        if self.memory is not None and self.memory.size():
            for it in self.memory.retrieve(question, k=3):
                hits.append(it.text[:200])
        if self.retriever is not None:
            try:
                for d in self.retriever.retrieve(question, k=2):
                    hits.append(d.text[:200])
            except Exception:
                pass

        system = SYSTEM_PROMPT
        if hits:
            system += "\n\n以下是从记忆与知识库召回的背景（供参考，不要直接照抄）：\n" + \
                      "\n".join(f"- {h}" for h in hits)

        return {
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": question}],
            "memory_hits": hits,
            "hops": 0,
        }

    def _supervisor(self, state: GraphState) -> Dict[str, Any]:
        hops = state.get("hops", 0) + 1
        if hops > self.max_hops:
            return {"route": "finish", "hops": hops}

        # 护栏：连续两次调同一个工具 → 说明在打转，直接进入分析
        steps = state.get("steps", [])
        if len(steps) >= 2 and steps[-1].get("name") == steps[-2].get("name"):
            return {"route": "analysis", "hops": hops}

        transcript = self._brief(state)
        msgs = [
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": f"用户问题：{state['question']}\n\n已执行：\n{transcript}"},
        ]
        try:
            with (self.tracer.span("llm", "supervisor", hop=hops)
                  if self.tracer else _null()) as sp:
                res = self.client.chat(msgs, temperature=0.0)
                sp["route"] = (res.text or "").strip().lower()[:12]
            route = (res.text or "").strip().lower()
        except Exception as e:  # noqa: BLE001
            return {"route": "finish", "hops": hops, "error": f"supervisor: {e}"}

        for candidate in ("data", "model", "analysis", "finish"):
            if candidate in route:
                return {"route": candidate, "hops": hops}
        return {"route": "finish", "hops": hops}

    def _run_agent(self, state: GraphState, tools: List[str], role: str) -> Dict[str, Any]:
        """通用 agent 节点：限定工具子集，执行工具调用，把结果写回 state。"""
        messages = list(state.get("messages", []))
        hint = ROLE_HINTS.get(role)
        if hint:
            # 把角色约束插到 system 之后、user 之前
            if messages and messages[0].get("role") == "system":
                messages = [messages[0],
                            {"role": "system", "content": hint}] + messages[1:]
            else:
                messages = [{"role": "system", "content": hint}] + messages

        msgs = self.short_memory.compact(messages)
        bundle = [
            {"type": "function", "function": s["function"]}
            for s in self.registry.schemas() if s["function"]["name"] in tools
        ]

        out_msgs: List[dict] = []
        out_steps: List[dict] = []
        try:
            with (self.tracer.span("llm", f"{role}_agent", tools=len(bundle))
                  if self.tracer else _null()) as sp:
                res = self.client.chat(msgs, tools=bundle or None)
                sp["tool_calls"] = len(res.tool_calls)
        except Exception as e:  # noqa: BLE001
            return {"messages": [{"role": "assistant", "content": f"（{role} 调用失败: {e}）"}],
                    "steps": []}

        if not res.wants_tool:
            if res.text:
                out_msgs.append({"role": "assistant", "content": res.text})
            return {"messages": out_msgs, "steps": out_steps}

        out_msgs.append({
            "role": "assistant", "content": res.text or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.name,
                                         "arguments": json.dumps(tc.arguments, ensure_ascii=False)}}
                           for tc in res.tool_calls],
        })
        for tc in res.tool_calls:
            result = self.registry.call(tc.name, tc.arguments)
            out_steps.append({"role": role, "name": tc.name,
                              "arguments": tc.arguments, "result": result})
            out_msgs.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name,
                             "content": json.dumps(result, ensure_ascii=False)})
        return {"messages": out_msgs, "steps": out_steps}

    def _data_agent(self, state: GraphState) -> Dict[str, Any]:
        return self._run_agent(state, DATA_TOOLS, "data")

    def _model_agent(self, state: GraphState) -> Dict[str, Any]:
        return self._run_agent(state, MODEL_TOOLS, "model")

    def _analyst(self, state: GraphState) -> Dict[str, Any]:
        msgs = self.short_memory.compact(list(state.get("messages", [])))
        msgs.append({"role": "user",
                     "content": "请基于以上已获取的数据，用中文给出结论与依据，"
                                "引用数值时带单位；如果数据不足以支撑结论，直接说明。"})
        try:
            with (self.tracer.span("llm", "analyst") if self.tracer else _null()):
                res = self.client.chat(msgs)
            return {"messages": [{"role": "assistant", "content": res.text or ""}]}
        except Exception as e:  # noqa: BLE001
            return {"messages": [{"role": "assistant", "content": f"（分析失败: {e}）"}]}

    def _finalize(self, state: GraphState) -> Dict[str, Any]:
        answer = ""
        for m in reversed(state.get("messages", [])):
            if m.get("role") == "assistant" and (m.get("content") or "").strip():
                answer = m["content"].strip()
                break
        if not answer:
            answer = "（本轮没有产出结论，可能需要补充数据或换一种问法）"
        if self.memory is not None:
            try:
                self.memory.add(state["question"], answer)
            except Exception:
                pass
        return {"answer": answer}

    # ------------------------------------------------------------------
    def _brief(self, state: GraphState) -> str:
        """把已执行步骤（含结果摘要）压成给 supervisor 看的简报。"""
        steps = state.get("steps", [])
        if not steps:
            return "（尚未执行任何工具）"
        lines = []
        for s in steps[-4:]:
            try:
                txt = json.dumps(s.get("result"), ensure_ascii=False)
            except Exception:
                txt = str(s.get("result"))
            lines.append(f"- [{s.get('role')}] {s.get('name')}"
                         f"({json.dumps(s.get('arguments'), ensure_ascii=False)[:60]})"
                         f" → {txt[:180]}")
        return "\n".join(lines)

    def _build(self):
        g = StateGraph(GraphState)
        g.add_node("recall", self._recall)
        g.add_node("supervisor", self._supervisor)
        g.add_node("data_agent", self._data_agent)
        g.add_node("model_agent", self._model_agent)
        g.add_node("analyst", self._analyst)
        g.add_node("finalize", self._finalize)

        g.add_edge(START, "recall")
        g.add_edge("recall", "supervisor")
        g.add_conditional_edges(
            "supervisor",
            lambda s: s.get("route", "finish"),
            {"data": "data_agent", "model": "model_agent",
             "analysis": "analyst", "finish": "finalize"},
        )
        g.add_edge("data_agent", "supervisor")
        g.add_edge("model_agent", "supervisor")
        g.add_edge("analyst", "supervisor")
        g.add_edge("finalize", END)
        return g.compile()

    # ------------------------------------------------------------------
    def ask(self, question: str) -> dict:
        """执行一次多 agent 分析，返回与 ForecastAgent 兼容的结果字典。"""
        init: GraphState = {"question": question, "messages": [], "steps": [],
                            "route": "", "hops": 0}
        out = self.graph.invoke(init)
        steps = out.get("steps", [])
        return {
            "answer": out.get("answer", ""),
            "steps": steps,
            "rounds": out.get("hops", 0),
            "memory_hits": len(out.get("memory_hits", []) or []),
            "error": out.get("error", ""),
            "transcript": "\n".join(
                f"{i}. [{s['role']}] {s['name']}({s['arguments']})"
                for i, s in enumerate(steps, 1)) or "（未调用工具）",
        }


class _null:
    def __enter__(self):
        return {}

    def __exit__(self, *a):
        return False
