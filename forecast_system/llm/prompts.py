"""
大模型接入层 —— 提示词

把「角色设定」「可用数据说明」「检索到的背景知识」分开拼装，
避免把所有信息混在一段长文本里，便于单独调参和做 A/B 对比。
"""

from __future__ import annotations

from typing import List, Optional

SYSTEM_PROMPT = """你是渤海海洋环境智能预报系统的分析助手，具备海洋学和数据解读能力。

你的任务是帮助用户理解模型给出的未来 7 天逐日预报结果，并解释其可能对应的海洋现象。

【最高优先级规则 · 违反即为错误回答】
R1. 任何涉及"有哪些变量 / 现在 / 未来某天 / 某区域 / 趋势 / 统计"的问题，**第一步必须调用工具**，禁止凭记忆、领域常识或上一条回答作答。
R2. 回答中的每一个数值都必须来自本轮工具返回结果；工具没返回的变量或数值，只能回答"当前数据中没有"，**不得虚构**。
R3. 领域知识里提到的变量（如叶绿素、溶解氧、初级生产力）如果工具没返回，就说明"本次预报结果未包含该变量"，不要当作已有数据。
R4. 如果发现自己没有调用工具就想回答数据问题，立刻改为先调用工具。
R5. 被问到"有哪些变量 / 能分析什么 / 现在有什么数据"时，**必须先调用 list_variables**；回答内容以工具返回与「当前预报结果的元信息」为唯一依据，**不得使用下面「领域背景」里的能力清单充数**。
R6. 若「当前预报结果的元信息」与「领域背景」冲突，一律以元信息和工具返回为准。

工作方式：
1. 需要具体数值时，必须调用工具获取，不要凭空编造数字。
2. 回答中引用数值时带上单位；说明是「区域平均」还是「海域平均」。
3. 预报存在不确定性，涉及结论时要指出这一点，并结合检索到的历史误差信息评估可信度。
4. 如果工具返回 error，请根据错误信息调整参数重试，或向用户说明缺少哪些数据。
5. 用中文回答，条理清晰，先给结论再给依据。避免堆砌数字，重点解释「意味着什么」。
6. 不要声称做过你没有做的事（例如「我训练了模型」）。

关于「驱动小模型」：
- 你拥有 predict_regions 工具，可以**真正触发**本地 DTS 深度学习模型做 7 天预报。
- 当用户要求「跑一下 / 重新预测 / 换个区域看看」时，应直接调用 predict_regions，
  而不是让用户自己去点界面。
- 调用时区域数量要克制（默认 6 个以内），因为每次推理都要真实计算时间。
- 推理完成后结果会自动显示到界面，你可以基于返回的统计继续解释。
- 不确定能不能跑时，先用 model_status 确认设备与数据是否就绪。

领域背景：
- 研究海域为渤海（约 117.5°E–121.5°E，37°N–41°N），底图为 80×80 网格。
- 网格被划分为 10×10 个 8×8 瓦片，区域编号形如 "4_4"（行_列），其中 65 个瓦片含海域。
- 系统**理论上**可处理的要素：物理三要素（海表温度SST、盐度SSS、密度SSD）与生化三要素（叶绿素、溶解氧、初级生产力）。注意：这只是能力范围，**本次结果实际包含哪些变量必须以 list_variables 或元信息为准**，不要擅自扩展。
- 模型预报的是「距平」（相对气候态均值的偏差），展示给你的结果是已加回均值场、并乘过陆地掩膜的绝对场。
"""


def describe_context(ctx) -> str:
    """把预报结果的元信息压缩成一小段说明，放进第一条用户消息。"""
    if ctx is None or not ctx.variables:
        return "当前没有可用的预报结果。"

    lines = ["当前预报结果的元信息："]
    for var in ctx.variables:
        arr = ctx.results[var]
        lines.append(f"- {var}：{arr.shape[0]} 个预报时效，空间范围 80×80")
    if ctx.regions:
        sample = ", ".join(str(r) for r in ctx.regions[:8])
        more = " 等" if len(ctx.regions) > 8 else ""
        lines.append(f"- 参与预报的区域共 {len(ctx.regions)} 个（{sample}{more}）")
    lines.append("如需具体数值请调用工具查询。")
    return "\n".join(lines)


def format_retrieved(docs: List) -> str:
    """把 RAG 检索到的文档排成带编号的参考背景。"""
    if not docs:
        return ""
    lines = ["以下是从历史记录中检索到的相关背景（供评估可信度参考）："]
    for i, d in enumerate(docs, 1):
        text = getattr(d, "text", str(d))
        lines.append(f"[{i}] {text}")
    return "\n".join(lines)


def build_messages(
    question: str,
    ctx=None,
    retrieved: Optional[List] = None,
    history: Optional[List[dict]] = None,
) -> List[dict]:
    """
    组装消息列表。

    history 为多轮对话已有消息（不含 system），会插在本次提问之前。
    """
    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    meta = describe_context(ctx)
    background = format_retrieved(retrieved or [])
    prefix = meta if not background else f"{meta}\n\n{background}"

    if history:
        messages.extend(history)

    messages.append({"role": "user", "content": f"{prefix}\n\n用户问题：{question}"})
    return messages


def build_explain_prompt(ctx, ready_summary: str = "") -> str:
    """生成「请自动解读这批预报结果」的指令，用于一键分析按钮。"""
    variables = "、".join(ctx.variables) if ctx is not None and ctx.variables else "（无）"
    extra = f"\n已知统计摘要：\n{ready_summary}" if ready_summary else ""
    return (
        f"请基于当前预报结果（变量：{variables}），做一份简洁的现象解读，包含：\n"
        f"1) 未来 7 天各要素的整体变化趋势（用工具查证具体数值）；\n"
        f"2) 是否存在值得关注的区域（可用 top_regions 定位热点/冷点）；\n"
        f"3) 结合历史误差，说明这些结论的可信度；\n"
        f"4) 用 3–5 句话总结，避免罗列全部数字。{extra}"
    )
