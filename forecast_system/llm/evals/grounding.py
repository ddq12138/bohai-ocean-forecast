"""
答案级评测：数值可追溯性（grounding）与一致性（consistency）。

背景
----
原来的评测只校验「工具选对了吗」（协议级），无法回答「答案里的数字是真的吗」。
本模块补上两个业务级指标：

1. faithfulness：答案中出现的**数据型数字**，能否在**本轮工具返回**中找到出处。
   - 先收集工具返回里的全部数值，并补上「两两之差」的派生值
     （模型常把 30.231-30.082 说成 0.149，这属于合法派生，不算编造）。
   - 再从答案里抽取数字声明。为避免噪声，只统计**有效数字 ≥ 3 位**的数字，
     并先屏蔽区域编号（4_4）、预报时效（第 1 天）、常见计数（7 天/12 个工具）。
   - 命中判定：绝对差 ≤ 0.01 或 相对差 ≤ 0.2%（容忍合理四舍五入）。

2. consistency：同一问题重复采样 K 次，看「结论方向 + 数字集合」是否稳定。

用法
----
    from llm.evals.grounding import check_grounding, answer_signature
    r = check_grounding(answer, [step.result, ...])
    # r = {"claims": [...], "grounded": [...], "ungrounded": [...], "faithfulness": 1.0}
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple

# 数字 token：支持整数、小数、科学计数法
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

# 需要先屏蔽的噪声：区域编号(4_4)、时效(第 1 天)、网格/尺寸(80×80)、数量(7 天/12 个工具)
_MASK_PATTERNS = [
    re.compile(r"\b\d+_\d+\b"),           # 4_4 区域编号
    re.compile(r"第\s*\d+\s*[天日]"),      # 第 1 天
    re.compile(r"\d+\s*[×xX]\s*\d+"),      # 80×80
    re.compile(r"\d+\s*[天日]"),           # 7 天
    re.compile(r"\d+\s*个?\s*(?:工具|变量|区域|瓦片|步|轮|条)"),
]

_DIRECTION_WORDS = ("上升", "下降", "升高", "降低", "增加", "减少", "持平", "不变",
                    "走强", "走弱", "偏高", "偏低", "增温", "降温")


# ----------------------------------------------------------------------
# 数值抽取
# ----------------------------------------------------------------------
def _sig_digits(token: str) -> int:
    """粗略计算有效数字位数：去掉符号、小数点、前导零与指数。"""
    t = token.lstrip("-").split("e")[0].split("E")[0].replace(".", "")
    t = t.lstrip("0")
    return len(t)


def extract_claims(text: str, min_sig: int = 3) -> List[float]:
    """从自然语言答案中抽取「数据型」数字声明。"""
    if not text:
        return []
    masked = text
    for pat in _MASK_PATTERNS:
        masked = pat.sub(" ", masked)

    claims: List[float] = []
    for m in _NUM_RE.finditer(masked):
        tok = m.group(0)
        if _sig_digits(tok) < min_sig:
            continue
        try:
            claims.append(float(tok))
        except ValueError:
            continue
    return claims


def _iter_numbers(obj: Any) -> Iterable[float]:
    """递归收集工具返回里的全部数值。"""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield float(obj)
    elif isinstance(obj, str):
        for m in _NUM_RE.finditer(obj):
            try:
                yield float(m.group(0))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_numbers(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _iter_numbers(v)


def _iter_float_lists(obj: Any) -> Iterable[List[float]]:
    """找出「纯数值列表」（如 day_1_to_day_7_mean），用于生成派生差值。"""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_float_lists(v)
    elif isinstance(obj, (list, tuple)):
        if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            yield [float(x) for x in obj]
        else:
            for v in obj:
                yield from _iter_float_lists(v)


def build_pool(tool_results: Sequence[Any], max_list_pair: int = 12) -> List[float]:
    """构建「可追溯数值池」：工具返回值 + 两两派生差值。"""
    pool: List[float] = []
    for res in tool_results:
        pool.extend(_iter_numbers(res))
        for lst in _iter_float_lists(res):
            head = lst[:max_list_pair]
            for i in range(len(head)):
                for j in range(i + 1, len(head)):
                    pool.append(abs(head[i] - head[j]))
    # 去重（按 3 位小数），控制规模
    return list({round(v, 3) for v in pool})


# ----------------------------------------------------------------------
# 命中判定
# ----------------------------------------------------------------------
def _match(value: float, pool: Sequence[float]) -> bool:
    for cand in pool:
        if abs(value - cand) <= max(0.01, abs(cand) * 0.002):
            return True
    return False


def check_grounding(answer: str, tool_results: Sequence[Any],
                    min_sig: int = 3) -> Dict[str, Any]:
    """校验答案里的数据型数字是否都能在工具返回（含派生）中找到。"""
    claims = extract_claims(answer or "", min_sig=min_sig)
    pool = build_pool(tool_results)

    grounded = [c for c in claims if _match(c, pool)]
    ungrounded = [c for c in claims if not _match(c, pool)]

    total = len(claims)
    return {
        "claims": total,
        "grounded": len(grounded),
        "ungrounded": ungrounded,
        "faithfulness": round(len(grounded) / total, 3) if total else None,
        "no_tool_calls": len(tool_results) == 0,
    }


# ----------------------------------------------------------------------
# 一致性
# ----------------------------------------------------------------------
def answer_signature(answer: str, top_k: int = 6) -> Tuple[str, Tuple[float, ...]]:
    """把答案压成「方向 + 数字集合」的签名，用于跨采样比较是否稳定。"""
    text = answer or ""
    direction = "其他"
    for w in _DIRECTION_WORDS:
        if w in text:
            direction = w
            break
    nums = sorted({round(v, 3) for v in extract_claims(text)}, key=lambda x: -abs(x))[:top_k]
    return direction, tuple(nums)


def consistency(signatures: Sequence[Tuple[str, Tuple[float, ...]]]) -> Dict[str, Any]:
    """多次采样之间的一致性：以多数签名为准。"""
    if len(signatures) < 2:
        return {"samples": len(signatures), "consistent": None, "majority_ratio": None}
    from collections import Counter
    counter = Counter(signatures)
    top = counter.most_common(1)[0][1]
    return {
        "samples": len(signatures),
        "consistent": top == len(signatures),
        "majority_ratio": round(top / len(signatures), 3),
    }
