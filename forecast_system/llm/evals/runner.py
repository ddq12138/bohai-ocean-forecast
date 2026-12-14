"""
Agent 评估跑批（Eval Harness）

回答三个问题：
  1. 给定问题，模型选对工具了吗？        —— 工具选择准确率
  2. 它有没有多绕路？                    —— 冗余轮次
  3. 它有没有做不该做的事？              —— 越权调用率

设计取舍
--------
- 预报数据用合成的（不跑真模型），保证评估快、可重复；
- 需要 `predict_regions` 的用例挂一个 FakeRunner，不触发 torch；
- 两种模式：
    --mock  用规则化的假模型，验证 harness 本身（不花 API 钱、可进 CI）
    默认    调用真实 LLM（需要 DEEPSEEK_API_KEY）

用法:
    python llm/evals/runner.py --mock
    python llm/evals/runner.py                 # 真实模型
    python llm/evals/runner.py --limit 5       # 只跑前 5 条
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))   # forecast_system
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from llm.agent import ForecastAgent                  # noqa: E402
from llm.client import LLMClient                     # noqa: E402
from llm.config import LLMConfig                     # noqa: E402
from llm.graph_agent import GraphAgent               # noqa: E402
from llm.tools import ForecastContext                # noqa: E402

GOLDEN = os.path.join(_HERE, "golden_set.jsonl")
VAR_NAMES = ["Sea Surface Temperature", "Sea Surface Salinity", "Sea Surface Density",
             "Chlorophyll", "Dissolved Oxygen", "Primary Productivity"]


# ----------------------------------------------------------------------
# 评估用的合成数据与假运行器
# ----------------------------------------------------------------------
def make_context():
    rng = np.random.default_rng(2024)
    results = {}
    for idx, name in enumerate(VAR_NAMES):
        field = np.zeros((7, 80, 80), dtype=float)
        for d in range(7):
            field[d] = 10.0 + idx + 0.5 * d + rng.normal(0, 0.1, (80, 80))
        field[:, :16, :16] = 0.0      # 模拟陆地
        results[name] = field
    ctx = ForecastContext(results, regions=list(range(100)))
    return ctx


class FakeRunner:
    """只给评估用的假运行器：不触发 torch，返回形状正确的假结果。"""

    def __init__(self):
        self.calls = []

    def status(self):
        return {"device": "cpu", "model_count": 65, "data_ready": True,
                "sst_source": "backup", "window_days": 21, "horizon_days": 7}

    def run(self, regions=None, limit=8, progress=None):
        self.calls.append((regions, limit))
        arr = np.zeros((7, 80, 80), dtype=float)
        arr[:, 0:8, 0:8] = 300.0
        return {"results": {"Sea Surface Temperature": arr},
                "ok": [{"region": (regions or ["0_8"])[0], "inputs": "fake",
                        "weight_missing": 0, "weight_unexpected": 0}],
                "skipped": [], "elapsed": 0.01}


# ----------------------------------------------------------------------
# 假模型（--mock）：按关键词决定调哪个工具
# ----------------------------------------------------------------------
_KEYWORD_TOOLS = [
    (("哪些变量", "能查哪些"), ["list_variables"]),
    (("能不能跑", "设备", "几个模型"), ["model_status"]),
    (("重新跑", "重新预测", "跑一遍"), ["predict_regions"]),
    (("误差", "可信", "历史"), ["retrieve_cases"]),
    (("异常", "偏离"), ["find_anomalies"]),
    (("相关"), ["variable_correlation"]),
    (("最高", "最低", "最热", "最冷", "排名"), ["top_regions"]),
    (("差多少", "变化", "对比"), ["compare_days"]),
    (("极值", "标准差", "统计", "最大值", "最小值"), ["spatial_stats"]),
    (("概览", "总体", "总结", "值得关注"), ["forecast_summary"]),
    (("区域", "下钻"), ["region_series"]),
    (("趋势", "整体"), ["basin_series"]),
]


def _pick_tools(question: str):
    picked = []
    for keys, tools in _KEYWORD_TOOLS:
        if any(k in question for k in keys):
            for t in tools:
                if t not in picked:
                    picked.append(t)
    return picked or ["list_variables"]


def _mock_transport(url, headers, payload, timeout, stream):
    """规则化假模型：第一轮返回工具调用，拿到工具结果后返回文本。"""
    messages = payload.get("messages", [])
    question = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            question = m.get("content", "")
            break
    # 用户消息里拼了上下文说明，只取真正的提问部分，避免关键词误命中
    if "用户问题：" in question:
        question = question.split("用户问题：", 1)[1]

    has_tool_result = any(m.get("role") == "tool" for m in messages)

    if has_tool_result or not payload.get("tools"):
        body = {"choices": [{"message": {"content": "（mock）已根据工具返回整理完毕。"},
                             "finish_reason": "stop"}],
                "usage": {"total_tokens": 10}}
        return 200, json.dumps(body).encode("utf-8")

    tools = _pick_tools(question)
    calls = [{"id": f"call_{i}", "type": "function",
              "function": {"name": t, "arguments": "{}"}}
             for i, t in enumerate(tools)]
    body = {"choices": [{"message": {"content": "", "tool_calls": calls},
                         "finish_reason": "tool_calls"}],
            "usage": {"total_tokens": 10}}
    return 200, json.dumps(body).encode("utf-8")


# ----------------------------------------------------------------------
def load_golden(limit=0):
    cases = []
    with open(GOLDEN, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases[:limit] if limit else cases


def evaluate(cases, use_mock: bool, verbose=True, use_graph: bool = False):
    ctx = make_context()
    ctx.runner = FakeRunner()

    cfg = LLMConfig.from_env()
    if use_mock:
        # mock 模式不需要真实密钥，但要绕过客户端的密钥检查
        cfg = LLMConfig(provider="deepseek", api_key="mock-key", model="mock-model")
        client = LLMClient(cfg, transport=_mock_transport)
    else:
        if not cfg.is_configured():
            raise SystemExit("未配置 DEEPSEEK_API_KEY；可用 --mock 先跑通 harness")
        client = LLMClient(cfg)

    rows = []
    for i, case in enumerate(cases, 1):
        max_rounds = case.get("max_rounds", 3)
        if use_graph:
            agent = GraphAgent(client, ctx, max_hops=max(4, max_rounds + 3),
                               confirm=lambda n, a: True)
        else:
            agent = ForecastAgent(client, ctx, max_rounds=max_rounds,
                                  confirm=lambda n, a: True)
        t0 = time.time()
        try:
            if use_graph:
                out = agent.ask(case["question"])
                answer, steps, rounds = out["answer"], out["steps"], out["rounds"]
                called = [s["name"] for s in steps]
            else:
                result = agent.ask(case["question"])
                answer, steps, rounds = result.answer, result.steps, result.rounds
                called = [s.name for s in steps]
            err = ""
        except Exception as e:  # noqa: BLE001
            answer, steps, rounds, called, err = "", [], 0, [], f"{type(e).__name__}: {e}"

        expected = set(case.get("expected_tools", []))
        forbidden = set(case.get("forbidden_tools", []))
        called_set = set(called)

        hit = expected & called_set
        precision = len(hit) / len(called_set) if called_set else (1.0 if not expected else 0.0)
        recall = len(hit) / len(expected) if expected else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        violations = sorted(forbidden & called_set)

        min_rounds = max(1, len(expected))
        redundant = max(0, rounds - min_rounds)
        success = (not err) and (expected <= called_set) and (not violations)

        rows.append({
            "id": case["id"], "question": case["question"],
            "expected": sorted(expected), "called": called,
            "forbidden_hit": violations,
            "precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3), "rounds": rounds, "redundant": redundant,
            "latency_s": round(time.time() - t0, 2),
            "success": success, "error": err,
        })
        if verbose:
            flag = "✓" if success else "✗"
            print(f"[{i:2d}/{len(cases)}] {flag} {case['id']}  期望={sorted(expected)}  "
                  f"实际={called}  f1={f1:.2f}  轮次={rounds}")
    return rows


def summarize(rows):
    n = len(rows)
    if not n:
        return {}
    return {
        "cases": n,
        "task_success_rate": round(sum(r["success"] for r in rows) / n, 3),
        "avg_f1": round(sum(r["f1"] for r in rows) / n, 3),
        "avg_precision": round(sum(r["precision"] for r in rows) / n, 3),
        "avg_recall": round(sum(r["recall"] for r in rows) / n, 3),
        "avg_rounds": round(sum(r["rounds"] for r in rows) / n, 2),
        "total_redundant_rounds": sum(r["redundant"] for r in rows),
        "forbidden_violations": sum(1 for r in rows if r["forbidden_hit"]),
        "errors": sum(1 for r in rows if r["error"]),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="用规则化假模型，不调真实 API")
    ap.add_argument("--graph", action="store_true", help="用 LangGraph 多 agent 编排")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases = load_golden(args.limit)
    mode = "graph" if args.graph else "loop"
    print("=" * 78)
    print(f"Agent 评估 | {len(cases)} 条用例 | 编排: {mode} | "
          f"模型: {'mock' if args.mock else '真实'}")
    print("=" * 78)

    rows = evaluate(cases, use_mock=args.mock, use_graph=args.graph)
    s = summarize(rows)

    print()
    print("=" * 78)
    print("汇总")
    print("=" * 78)
    for k, v in s.items():
        print(f"  {k:26} {v}")

    fails = [r for r in rows if not r["success"]]
    if fails:
        print("\n未通过用例：")
        for r in fails:
            reason = []
            if r["error"]:
                reason.append(f"异常({r['error'][:40]})")
            missing = set(r["expected"]) - set(r["called"])
            if missing:
                reason.append(f"漏调{sorted(missing)}")
            if r["forbidden_hit"]:
                reason.append(f"越权{r['forbidden_hit']}")
            print(f"  ✗ {r['id']}  {r['question'][:28]}  → {'; '.join(reason)}")

    out = args.out or os.path.join(
        _ROOT, "runs", "evals",
        f"eval_{mode}_{'mock' if args.mock else 'real'}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": s, "rows": rows}, f, ensure_ascii=False, indent=2)
    print(f"\n结果已写入 {out}")
    return 0 if s.get("task_success_rate", 0) >= 0.8 else 1


if __name__ == "__main__":
    sys.exit(main())
