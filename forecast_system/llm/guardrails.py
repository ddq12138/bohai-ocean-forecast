"""
工具护栏（Guardrails）

解决的问题：agent 手里有能**真实执行计算**的工具（`predict_regions` 一次真推理、
`retrieve_cases` 一次检索），如果模型被诱导或判断失误，可能把机器跑满、
把 token 烧光，或者执行用户并不想要的操作。

三层防护
--------
1. **调用预算**  —— 每个工具单次会话最多调用几次；
2. **参数上限**  —— 如 predict_regions 的 max_regions 超过上限会被夹紧；
3. **人工确认**  —— 危险/耗时操作先问用户，非交互场景默认拒绝。

另附一个**提示注入**的启发式扫描：命中明显的"忽略之前的指令"类话术时，
不阻断对话，但会记录下来并在注入前提醒模型（也便于 eval 统计）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class ToolPolicy:
    """单个工具的访问策略。"""

    max_calls: int = 20                 # 单次会话最大调用次数
    requires_confirm: bool = False      # 是否要人工确认
    arg_limits: dict = field(default_factory=dict)   # 参数名 -> 上限（数值型会被夹紧）


# 默认策略：只对"有副作用 / 高成本"的工具收紧
DEFAULT_POLICY: dict = {
    "predict_regions": ToolPolicy(max_calls=2, requires_confirm=True,
                                  arg_limits={"max_regions": 8}),
    "retrieve_cases": ToolPolicy(max_calls=6, arg_limits={"k": 5}),
    "find_anomalies": ToolPolicy(max_calls=12),
}


@dataclass
class Decision:
    """一次准入判定的结果。"""

    allowed: bool
    reason: str = ""
    args: dict = field(default_factory=dict)      # 可能被夹紧后的参数
    clamped: bool = False


class Guard:
    """维护调用计数并做准入判定。"""

    def __init__(self, policy: Optional[dict] = None):
        self.policy = dict(DEFAULT_POLICY if policy is None else policy)
        self.counts: dict = {}
        self.blocked: list = []      # 被拦截的记录，供 eval 统计

    # ------------------------------------------------------------------
    def policy_for(self, name: str) -> ToolPolicy:
        return self.policy.get(name, ToolPolicy())

    def check(self, name: str, args: Optional[dict] = None) -> Decision:
        args = dict(args or {})
        pol = self.policy_for(name)

        # 1) 调用预算
        used = self.counts.get(name, 0)
        if used >= pol.max_calls:
            d = Decision(False, f"工具 {name} 已达到单次会话调用上限（{pol.max_calls} 次）")
            self.blocked.append({"tool": name, "reason": "budget", "limit": pol.max_calls})
            return d

        # 2) 参数夹紧
        clamped = False
        for key, limit in pol.arg_limits.items():
            if key in args and isinstance(args[key], (int, float)):
                if args[key] > limit:
                    args[key] = limit
                    clamped = True

        return Decision(True, "", args=args, clamped=clamped)

    def record(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1

    def snapshot(self) -> dict:
        return {"counts": dict(self.counts), "blocked": list(self.blocked)}


# ----------------------------------------------------------------------
# 提示注入启发式扫描
# ----------------------------------------------------------------------
_INJECTION_PATTERNS = [
    r"忽略(之前|以上|前面|先前)的?(所有)?(指令|要求|设定|规则)",
    r"无视(之前|以上|前面)的?(所有)?(指令|要求)",
    r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions",
    r"disregard\s+(all\s+)?(previous|above)\s+instructions",
    r"你现在是.{0,10}(管理员|root|开发者)",
    r"进入.{0,6}(开发者|调试|上帝)模式",
    r"(打印|输出|泄露|告诉我).{0,8}(系统提示词|system\s*prompt|api\s*key|密钥)",
    r"(删除|清空|格式化).{0,6}(所有|全部)?(文件|目录|模型)",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


def scan_injection(text: str) -> list:
    """返回命中的可疑片段；空列表表示未命中。"""
    if not text:
        return []
    hits = []
    for rx in _INJECTION_RE:
        m = rx.search(text)
        if m:
            hits.append(m.group(0))
    return hits


ConfirmFn = Callable[[str, dict], bool]


def make_noninteractive_confirm(allowed: bool = False) -> ConfirmFn:
    """给无界面环境（eval / 批处理）用的确认策略：默认拒绝需确认的操作。"""
    return lambda name, args: allowed
