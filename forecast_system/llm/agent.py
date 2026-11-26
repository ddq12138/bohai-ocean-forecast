"""
大模型接入层 —— 工具调用循环（Agent）

实现一个最小但完整的 function-calling 循环：

    用户提问
      → 模型决定调用工具
      → 本地执行工具，把结果作为 role=tool 的消息回传
      → 模型继续推理（可再次调用工具）
      → 直到模型给出最终文本回答，或达到最大轮数

与「把所有统计塞进 prompt」的一次性调用相比，这种方式让模型按需下钻，
prompt 更短、数字可追溯、也更容易扩展新工具。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .client import ChatResult, LLMClient, ToolCall
from .prompts import build_messages
from .tools import ForecastContext, ToolRegistry


@dataclass
class AgentStep:
    """一次工具调用的记录，便于界面展示与调试。"""

    name: str
    arguments: dict
    result: dict


@dataclass
class AgentResult:
    answer: str
    steps: List[AgentStep] = field(default_factory=list)
    rounds: int = 0
    truncated: bool = False

    def transcript(self) -> str:
        """把工具调用过程渲染成可读文本（用于日志或界面折叠区）。"""
        if not self.steps:
            return "（未调用工具）"
        lines = []
        for i, s in enumerate(self.steps, 1):
            args = ", ".join(f"{k}={v!r}" for k, v in s.arguments.items())
            payload = json.dumps(s.result, ensure_ascii=False)
            if len(payload) > 240:
                payload = payload[:240] + "..."
            lines.append(f"{i}. {s.name}({args}) → {payload}")
        return "\n".join(lines)


class ForecastAgent:
    """
    带工具能力的预报分析助手。

    参数:
    client     : LLMClient
    ctx        : ForecastContext（预报结果视图）
    retriever  : 可选的 RAG 索引（TfidfIndex）
    max_rounds : 最多几轮工具调用，防止模型陷入循环
    on_event   : 可选回调 (event_name, payload)，用于流式展示中间过程
    """

    def __init__(
        self,
        client: LLMClient,
        ctx: ForecastContext,
        retriever=None,
        max_rounds: int = 5,
        on_event: Optional[Callable[[str, dict], None]] = None,
    ):
        self.client = client
        self.ctx = ctx
        self.retriever = retriever
        self.registry = ToolRegistry(ctx, retriever=retriever)
        self.max_rounds = max_rounds
        self.on_event = on_event

    # ------------------------------------------------------------------
    def _emit(self, event: str, payload: dict) -> None:
        if self.on_event:
            try:
                self.on_event(event, payload)
            except Exception:
                pass  # 界面回调异常不应中断推理

    # ------------------------------------------------------------------
    def ask(self, question: str, history: Optional[List[dict]] = None) -> AgentResult:
        """处理一次提问，返回最终答案与工具调用轨迹。"""
        # 若提供了检索器，先做一次轻量检索作为背景注入
        retrieved = []
        if self.retriever is not None:
            try:
                retrieved = self.retriever.retrieve(question, k=3)
            except Exception:
                retrieved = []

        messages = build_messages(question, ctx=self.ctx, retrieved=retrieved,
                                  history=history)
        steps: List[AgentStep] = []

        for round_idx in range(self.max_rounds):
            self._emit("thinking", {"round": round_idx + 1})

            result: ChatResult = self.client.chat(messages, tools=self.registry.schemas())

            # 没有工具调用 → 这就是最终答案
            if not result.wants_tool:
                return AgentResult(
                    answer=result.text or "（模型未返回文本）",
                    steps=steps,
                    rounds=round_idx + 1,
                )

            # 把助手的工具调用意图写回对话历史
            messages.append(
                {
                    "role": "assistant",
                    "content": result.text or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in result.tool_calls
                    ],
                }
            )

            # 逐个执行工具，结果以 role=tool 回传
            for tc in result.tool_calls:
                self._emit("tool_call", {"name": tc.name, "arguments": tc.arguments})
                output = self.registry.call(tc.name, tc.arguments)
                steps.append(AgentStep(name=tc.name, arguments=tc.arguments, result=output))
                self._emit("tool_result", {"name": tc.name, "result": output})

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )

        # 超出轮数上限：要求模型基于已有信息直接作答，不再调用工具
        messages.append(
            {
                "role": "user",
                "content": "已达到工具调用次数上限，请基于目前掌握的信息直接给出最终回答，不要再调用工具。",
            }
        )
        final = self.client.chat(messages)
        return AgentResult(
            answer=final.text or "（模型未返回文本）",
            steps=steps,
            rounds=self.max_rounds,
            truncated=True,
        )

    # ------------------------------------------------------------------
    def explain(self) -> AgentResult:
        """一键解读：让模型自行决定查哪些数值。"""
        from .prompts import build_explain_prompt

        return self.ask(build_explain_prompt(self.ctx))
