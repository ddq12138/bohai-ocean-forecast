"""
记忆机制（Memory）

分两层，对应 agent 里常说的 short-term / long-term memory：

  短记忆（ShortTermMemory）：本次会话的消息窗口，按 **token 预算** 压缩，
                            而不是像原来那样机械地取最后 N 条。

  长记忆（LongTermMemory） ：跨会话持久化的事实/结论，落 JSONL，
                            检索复用 rag.TfidfIndex（零额外依赖）。

为什么短记忆要按 token 而不是按条数
------------------------------------
一条工具返回可能几百 token，一条用户问题只有十几 token。
按条数截断会导致"丢掉一条重要工具结果、却保留三条寒暄"。

设计取舍
--------
- 不引入向量库：项目已有 TF-IDF，长记忆规模在千条以内足够；
- 不调用额外的 LLM 做摘要（成本高、且会引入不确定性），
  改为对超长工具结果做**结构化压缩**（保留统计量，丢弃原始数组）。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

from .rag import Document, TfidfIndex


# ----------------------------------------------------------------------
# 粗略 token 估算（中英混排）
# ----------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """
    粗略估算 token 数：中文约 1 字 1 token，英文约 4 字符 1 token。
    只用于预算控制，不需要精确。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return cjk + max(1, other // 4)


def message_tokens(msg: dict) -> int:
    content = msg.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    extra = ""
    if msg.get("tool_calls"):
        extra = json.dumps(msg["tool_calls"], ensure_ascii=False)
    return estimate_tokens(content) + estimate_tokens(extra) + 4


# ----------------------------------------------------------------------
# 短记忆
# ----------------------------------------------------------------------
class ShortTermMemory:
    """
    维护消息窗口，保证总 token 不超过预算。

    保留规则（按优先级）：
      1. system 消息永远保留；
      2. 最后一轮 user 永远保留；
      3. 其余从新到旧填充；
      4. 早期 tool 结果被替换成一行摘要。
    """

    def __init__(self, budget_tokens: int = 6000, keep_recent: int = 2):
        self.budget = budget_tokens
        self.keep_recent = keep_recent

    def compact(self, messages: List[dict]) -> List[dict]:
        if not messages:
            return []

        total = sum(message_tokens(m) for m in messages)
        if total <= self.budget:
            return list(messages)

        system = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        if not rest:
            return system

        # 最后一条 user 必留
        last_user_idx = None
        for i in range(len(rest) - 1, -1, -1):
            if rest[i].get("role") == "user":
                last_user_idx = i
                break

        used = sum(message_tokens(m) for m in system)
        kept: List[dict] = []
        for i in range(len(rest) - 1, -1, -1):
            m = rest[i]
            must_keep = (i == last_user_idx) or (i >= len(rest) - self.keep_recent)
            cost = message_tokens(m)

            if must_keep or used + cost <= self.budget:
                kept.append(m)
                used += cost
            else:
                # 早期 tool 结果降级成一行摘要
                if m.get("role") == "tool":
                    kept.append({"role": "tool",
                                 "tool_call_id": m.get("tool_call_id", ""),
                                 "name": m.get("name", ""),
                                 "content": f"（较早的工具结果已省略，原长度 {len(str(m.get('content','')))} 字符）"})
                # 早期 assistant/user 直接丢弃

        kept.reverse()
        return system + kept

    @staticmethod
    def stats(messages: List[dict]) -> dict:
        return {
            "messages": len(messages),
            "tokens": sum(message_tokens(m) for m in messages),
        }


# ----------------------------------------------------------------------
# 长记忆
# ----------------------------------------------------------------------
@dataclass
class MemoryItem:
    text: str
    question: str = ""
    answer: str = ""
    tags: List[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)
    score: float = 0.0


class LongTermMemory:
    """跨会话记忆：落 JSONL，用 TF-IDF 检索。"""

    def __init__(self, path: str = "runs/memory/memory.jsonl"):
        self.path = path
        self.items: List[MemoryItem] = []
        self._index: Optional[TfidfIndex] = None
        self._dirty = True
        self._load()

    # ---------------- 读写 ----------------
    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.items.append(MemoryItem(
                        text=d.get("text", ""), question=d.get("question", ""),
                        answer=d.get("answer", ""), tags=d.get("tags", []),
                        ts=d.get("ts", 0.0)))
            self._dirty = True
        except OSError:
            pass

    def add(self, question: str, answer: str, tags: Optional[List[str]] = None) -> None:
        text = f"问：{question}\n答：{answer[:500]}"
        item = MemoryItem(text=text, question=question, answer=answer, tags=tags or [])
        self.items.append(item)
        self._dirty = True
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"text": item.text, "question": question,
                                    "answer": answer, "tags": item.tags, "ts": item.ts},
                                   ensure_ascii=False) + "\n")
        except OSError:
            pass

    # ---------------- 检索 ----------------
    def _ensure_index(self) -> None:
        if not self._dirty and self._index is not None:
            return
        docs = [Document(doc_id=str(i), text=it.text, meta={"ts": it.ts, "idx": i})
                for i, it in enumerate(self.items)]
        self._index = TfidfIndex(docs)
        self._dirty = False

    def retrieve(self, query: str, k: int = 3) -> List[MemoryItem]:
        if not self.items:
            return []
        self._ensure_index()
        hits = self._index.retrieve(query, k=k) if self._index else []
        out = []
        for h in hits:
            idx = h.meta.get("idx", -1)
            if 0 <= idx < len(self.items):
                it = self.items[idx]
                out.append(MemoryItem(text=it.text, question=it.question,
                                      answer=it.answer, tags=it.tags,
                                      ts=it.ts, score=h.score))
        return out

    def size(self) -> int:
        return len(self.items)

    def recent(self, k: int = 3) -> List[MemoryItem]:
        return sorted(self.items, key=lambda x: x.ts, reverse=True)[:k]
