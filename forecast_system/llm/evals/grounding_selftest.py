"""
grounding 校验器自检：证明「这个指标真的能抓到编造」。

运行：
    python -m llm.evals.grounding_selftest

设计：4 个用例，前 3 个必须通过、第 4 个必须被判定为编造。
任何一条不符合预期就返回非 0，可直接当作回归测试。
"""

from __future__ import annotations

import sys

from llm.evals.grounding import check_grounding, extract_claims

TOOL = {
    "variable": "Sea Surface Salinity",
    "region": "4_4",
    "unit": "PSU",
    "day_1_to_day_7_mean": [30.231, 30.227, 30.221, 30.204, 30.147, 30.131, 30.082],
}

CASES = [
    (
        "真实答案：数字全部来自工具",
        "第 1 天到第 7 天分别为 30.231、30.227、30.221、30.204、30.147、30.131、30.082 PSU。",
        {"min_faithfulness": 1.0, "expect_ungrounded": 0},
    ),
    (
        "派生答案：差值 0.149 是工具值的差，不应算编造",
        "第 1 天 30.231 PSU，第 7 天 30.082 PSU，共降低 0.149 PSU。",
        {"min_faithfulness": 1.0, "expect_ungrounded": 0},
    ),
    (
        "编造答案：必须被抓出来",
        "同期盐度约为 31.500 PSU，温度约 18.7 度。",
        {"max_faithfulness": 0.0, "expect_ungrounded": 2},
    ),
    (
        "区域编号/时效等噪声不应被当作数据声明",
        "4_4 区域第 1 天到第 7 天，80×80 网格，共 7 个预报时效。",
        {"claims": 0},
    ),
]


def main() -> int:
    failed = 0
    for name, answer, expect in CASES:
        r = check_grounding(answer, [TOOL])
        ok = True
        if "min_faithfulness" in expect:
            ok &= (r["faithfulness"] or 0) >= expect["min_faithfulness"]
        if "max_faithfulness" in expect:
            ok &= (r["faithfulness"] if r["faithfulness"] is not None else 0) <= expect["max_faithfulness"]
        if "expect_ungrounded" in expect:
            ok &= len(r["ungrounded"]) == expect["expect_ungrounded"]
        if "claims" in expect:
            ok &= r["claims"] == expect["claims"]

        flag = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"[{flag}] {name}")
        print(f"       claims={r['claims']} grounded={r['grounded']} "
              f"faithfulness={r['faithfulness']} ungrounded={r['ungrounded']}")

    print(f"\n{len(CASES) - failed}/{len(CASES)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
