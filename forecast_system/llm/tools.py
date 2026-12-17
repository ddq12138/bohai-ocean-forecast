"""
大模型接入层 —— 工具（function calling）

把「预报结果」包装成一组可被大模型调用的函数。模型自己决定调用哪个工具、
传什么参数，而不是让应用把所有数字塞进 prompt。这样：
  * prompt 体积从「6 变量 × 7 天 × 6400 格点」降到几百 token；
  * 模型可以按需多轮追问（先看总量，再下钻到某区域）；
  * 每个数字都可追溯到具体工具调用，便于核对与调试。
"""

from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np

from .guardrails import Guard


@contextmanager
def _null_span():
    """tracer 缺失时的占位上下文。"""
    yield {}

# 变量中英文别名 → 结果字典中的键
VARIABLE_ALIASES = {
    "sea surface temperature": "Sea Surface Temperature",
    "sst": "Sea Surface Temperature",
    "温度": "Sea Surface Temperature",
    "海表温度": "Sea Surface Temperature",
    "sea surface salinity": "Sea Surface Salinity",
    "sss": "Sea Surface Salinity",
    "盐度": "Sea Surface Salinity",
    "海表盐度": "Sea Surface Salinity",
    "sea surface density": "Sea Surface Density",
    "ssd": "Sea Surface Density",
    "dos": "Sea Surface Density",
    "密度": "Sea Surface Density",
    "海表密度": "Sea Surface Density",
    "chlorophyll": "Chlorophyll",
    "chl": "Chlorophyll",
    "叶绿素": "Chlorophyll",
    "dissolved oxygen": "Dissolved Oxygen",
    "o2": "Dissolved Oxygen",
    "溶解氧": "Dissolved Oxygen",
    "primary productivity": "Primary Productivity",
    "nppv": "Primary Productivity",
    "初级生产力": "Primary Productivity",
}

# 每个变量的物理单位，用于回答里带单位
VARIABLE_UNITS = {
    "Sea Surface Temperature": "K",
    "Sea Surface Salinity": "PSU",
    "Sea Surface Density": "kg/m³",
    "Chlorophyll": "mg/m³",
    "Dissolved Oxygen": "mmol/m³",
    "Primary Productivity": "mg C/m²/day",
}


class ToolError(Exception):
    """工具执行失败（参数非法、变量不存在等），会被回传给模型让其自行纠正。"""


class ForecastContext:
    """
    一次预测结果的只读视图，供各工具查询。

    除结果本身外，还可以携带：
    runner      —— 模型运行器（有它，AI 才能真的触发推理）
    on_results  —— 推理完成后把新结果推回界面的回调
    progress    —— 进度回调 (已完成, 总数, 当前区域)
    """

    def __init__(self, results: dict, regions=None, max_lead_day: int = 7,
                 runner=None, on_results=None, progress=None):
        self.results = {k: np.asarray(v, dtype=float) for k, v in (results or {}).items()}
        self.regions = list(regions or [])
        self.max_lead_day = max_lead_day
        self.runner = runner
        self.on_results = on_results
        self.progress = progress

    # ---------------- 基础查询 ----------------
    @property
    def variables(self) -> list:
        return sorted(self.results.keys())

    def resolve_variable(self, name: str) -> str:
        if name in self.results:
            return name
        key = VARIABLE_ALIASES.get(str(name).strip().lower())
        if key and key in self.results:
            return key
        for var in self.results:
            if str(name).strip().lower() in var.lower():
                return var
        raise ToolError(
            f"未知变量 {name!r}。可用变量: {', '.join(self.variables) or '（无）'}"
        )

    def field(self, variable: str, day: int) -> np.ndarray:
        """取某变量第 day 天（0 基）的二维场。"""
        var = self.resolve_variable(variable)
        arr = self.results[var]
        if day < 0 or day >= arr.shape[0]:
            raise ToolError(f"预报时效超出范围：day={day}，有效范围 0..{arr.shape[0] - 1}")
        return arr[day]

    def region_slice(self, region) -> tuple:
        """把 '4_4' 或 44 解析成 80×80 网格上的切片。"""
        if isinstance(region, str) and "_" in region:
            try:
                i, j = (int(x) for x in region.split("_"))
            except ValueError:
                raise ToolError(f"区域格式应为 '行_列'（如 '4_4'），收到 {region!r}")
        else:
            try:
                rid = int(region)
            except (TypeError, ValueError):
                raise ToolError(f"区域应为 'i_j' 或整数 id，收到 {region!r}")
            i, j = divmod(rid, 10)
        if not (0 <= i < 10 and 0 <= j < 10):
            raise ToolError(f"区域越界: {i}_{j}（应在 0_0..9_9 之间）")
        return i, j


def _ocean_only(values: np.ndarray) -> np.ndarray:
    """去掉陆地（0 值）与无效值，只保留海域像素。"""
    flat = np.asarray(values, dtype=float).ravel()
    flat = flat[np.isfinite(flat)]
    return flat[flat != 0]


def _fmt(x: float, digits: int = 3) -> float:
    return round(float(x), digits)


# --------------------------------------------------------------------------
# 工具实现
# --------------------------------------------------------------------------
def _tool_list_variables(ctx: ForecastContext, **_):
    return {
        "variables": [
            {"name": v, "unit": VARIABLE_UNITS.get(v, ""), "lead_days": int(ctx.results[v].shape[0])}
            for v in ctx.variables
        ],
        "variable_count": len(ctx.variables),
    }


def _tool_basin_series(ctx: ForecastContext, variable: str, **_):
    """整个预报海域的逐日均值序列（7 天）。"""
    var = ctx.resolve_variable(variable)
    arr = ctx.results[var]
    series = [_fmt(_ocean_only(arr[d]).mean()) if _ocean_only(arr[d]).size else None
              for d in range(arr.shape[0])]
    valid = [s for s in series if s is not None]
    change = _fmt(valid[-1] - valid[0]) if len(valid) >= 2 else None
    return {
        "variable": var,
        "unit": VARIABLE_UNITS.get(var, ""),
        "day_1_to_day_7_mean": series,
        "change_first_to_last": change,
    }


def _tool_region_series(ctx: ForecastContext, variable: str, region, **_):
    """指定区域（8×8 瓦片）的逐日均值序列。"""
    var = ctx.resolve_variable(variable)
    i, j = ctx.region_slice(region)
    arr = ctx.results[var][:, i * 8:(i + 1) * 8, j * 8:(j + 1) * 8]
    series = []
    for d in range(arr.shape[0]):
        vals = _ocean_only(arr[d])
        series.append(_fmt(vals.mean()) if vals.size else None)
    if all(s is None for s in series):
        raise ToolError(f"区域 {i}_{j} 在 {var} 上全部为陆地，无有效值")
    return {
        "variable": var,
        "region": f"{i}_{j}",
        "unit": VARIABLE_UNITS.get(var, ""),
        "day_1_to_day_7_mean": series,
    }


def _tool_spatial_stats(ctx: ForecastContext, variable: str, day: int, **_):
    """某一天的全局空间统计。"""
    var = ctx.resolve_variable(variable)
    vals = _ocean_only(ctx.field(var, int(day)))
    if vals.size == 0:
        raise ToolError("该时效没有有效的海域数据")
    return {
        "variable": var,
        "day": int(day) + 1,
        "unit": VARIABLE_UNITS.get(var, ""),
        "mean": _fmt(vals.mean()),
        "min": _fmt(vals.min()),
        "max": _fmt(vals.max()),
        "std": _fmt(vals.std()),
        "ocean_cells": int(vals.size),
    }


def _tool_top_regions(ctx: ForecastContext, variable: str, day: int, k: int = 5,
                      order: str = "highest", **_):
    """某天均值最高/最低的若干区域。"""
    var = ctx.resolve_variable(variable)
    arr = ctx.field(var, int(day))
    scored = []
    for i in range(10):
        for j in range(10):
            vals = _ocean_only(arr[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8])
            if vals.size:
                scored.append((f"{i}_{j}", _fmt(vals.mean())))
    if not scored:
        raise ToolError("该时效没有有效区域")
    reverse = str(order).lower() not in ("lowest", "min", "asc")
    scored.sort(key=lambda x: x[1], reverse=reverse)
    k = max(1, min(int(k), len(scored)))
    return {
        "variable": var,
        "day": int(day) + 1,
        "order": "highest" if reverse else "lowest",
        "regions": [{"region": r, "mean": v} for r, v in scored[:k]],
        "unit": VARIABLE_UNITS.get(var, ""),
    }


def _tool_compare_days(ctx: ForecastContext, variable: str, day_from: int, day_to: int, **_):
    """两个时效之间的空间变化。"""
    var = ctx.resolve_variable(variable)
    a = ctx.field(var, int(day_from))
    b = ctx.field(var, int(day_to))
    ma, mb = _ocean_only(a), _ocean_only(b)
    if ma.size == 0 or mb.size == 0:
        raise ToolError("对比的两个时效中存在无有效数据的情况")
    diff = b - a
    ocean = (a != 0) & (b != 0)
    return {
        "variable": var,
        "from_day": int(day_from) + 1,
        "to_day": int(day_to) + 1,
        "mean_change": _fmt(mb.mean() - ma.mean()),
        "max_increase": _fmt(np.nanmax(diff[ocean])) if ocean.any() else None,
        "max_decrease": _fmt(np.nanmin(diff[ocean])) if ocean.any() else None,
        "unit": VARIABLE_UNITS.get(var, ""),
    }


def _tool_find_anomalies(ctx: ForecastContext, variable: str, day: int, threshold: float = 2.0, **_):
    """
    异常区域检测：按各区域均值计算中位数与 MAD（绝对中位差），
    找出偏离超过 threshold 倍稳健标准差的区域。

    用中位数 + MAD 而不是均值 + 标准差，是因为海域里少量极端值
    会把均值和标准差一起拉偏，导致「异常」被淹没。
    """
    var = ctx.resolve_variable(variable)
    arr = ctx.field(var, int(day))

    regions, values = [], []
    for i in range(10):
        for j in range(10):
            vals = _ocean_only(arr[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8])
            if vals.size:
                regions.append(f"{i}_{j}")
                values.append(float(vals.mean()))

    if len(values) < 3:
        raise ToolError("有效区域太少，无法做异常检测")

    med = float(np.median(values))
    mad = float(np.median(np.abs(np.array(values) - med)))
    # 1.4826 使 MAD 在正态分布下与标准差一致
    scale = 1.4826 * mad if mad > 1e-12 else 0.0
    if scale == 0.0:
        return {"variable": var, "day": int(day) + 1, "note": "各区域差异过小，未检出异常", "anomalies": []}

    flags = []
    for r, v in zip(regions, values):
        z = (v - med) / scale
        if abs(z) >= float(threshold):
            flags.append({"region": r, "mean": _fmt(v), "z_score": _fmt(z),
                          "direction": "偏高" if z > 0 else "偏低"})
    flags.sort(key=lambda d: -abs(d["z_score"]))

    return {
        "variable": var,
        "day": int(day) + 1,
        "unit": VARIABLE_UNITS.get(var, ""),
        "baseline_median": _fmt(med),
        "robust_scale": _fmt(scale, 4),
        "threshold": float(threshold),
        "anomaly_count": len(flags),
        "anomalies": flags[:10],
    }


def _tool_variable_correlation(ctx: ForecastContext, variable_a: str, variable_b: str, mode: str = "spatial", **_):
    """
    两个变量之间的相关性。

    mode="spatial"：把 7 天 × 海域格点展平后求 Pearson r（看空间形态是否同步）；
    mode="temporal"：逐区域看 7 天序列的 r，再取平均（看时间演变是否同步）。
    """
    va = ctx.resolve_variable(variable_a)
    vb = ctx.resolve_variable(variable_b)
    if va == vb:
        raise ToolError("请提供两个不同的变量")

    A, B = ctx.results[va], ctx.results[vb]
    if A.shape != B.shape:
        raise ToolError(f"两个变量形状不一致: {A.shape} vs {B.shape}")

    if mode == "temporal":
        rs = []
        for i in range(10):
            for j in range(10):
                a = A[:, i * 8:(i + 1) * 8, j * 8:(j + 1) * 8]
                b = B[:, i * 8:(i + 1) * 8, j * 8:(j + 1) * 8]
                m = (a[0] != 0) & (b[0] != 0)
                if m.sum() < 4:
                    continue
                a_ts = a[:, m].mean(axis=1)
                b_ts = b[:, m].mean(axis=1)
                if a_ts.std() < 1e-12 or b_ts.std() < 1e-12:
                    continue
                rs.append(float(np.corrcoef(a_ts, b_ts)[0, 1]))
        if not rs:
            raise ToolError("没有足够的变化区域可用于时间相关性分析")
        return {"variable_a": va, "variable_b": vb, "mode": "temporal",
                "regions_used": len(rs), "mean_r": _fmt(np.mean(rs), 4),
                "min_r": _fmt(np.min(rs), 4), "max_r": _fmt(np.max(rs), 4)}

    # 空间模式：逐日求 r 后平均
    rs = []
    for d in range(A.shape[0]):
        m = (A[d] != 0) & (B[d] != 0)
        if m.sum() < 10:
            continue
        a, b = A[d][m], B[d][m]
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        rs.append(float(np.corrcoef(a, b)[0, 1]))
    if not rs:
        raise ToolError("没有足够的海域格点可用于空间相关性分析")
    return {"variable_a": va, "variable_b": vb, "mode": "spatial",
            "daily_r": [_fmt(r, 4) for r in rs],
            "mean_r": _fmt(np.mean(rs), 4)}


def _tool_forecast_summary(ctx: ForecastContext, **_):
    """
    一次返回全部变量的紧凑摘要（第1天、第7天海域均值、变化量、最热/最冷区域）。
    比逐个调用 basin_series + top_regions 省好几轮工具调用。
    """
    out = []
    for var in ctx.variables:
        arr = ctx.results[var]
        d1, d7 = _ocean_only(arr[0]), _ocean_only(arr[-1])
        if d1.size == 0 or d7.size == 0:
            continue
        # 第 7 天的区域极值
        reg_scores = []
        for i in range(10):
            for j in range(10):
                vals = _ocean_only(arr[-1][i * 8:(i + 1) * 8, j * 8:(j + 1) * 8])
                if vals.size:
                    reg_scores.append((f"{i}_{j}", float(vals.mean())))
        reg_scores.sort(key=lambda x: x[1], reverse=True)
        out.append({
            "variable": var,
            "unit": VARIABLE_UNITS.get(var, ""),
            "day1_mean": _fmt(d1.mean()),
            "day7_mean": _fmt(d7.mean()),
            "change": _fmt(d7.mean() - d1.mean()),
            "top_region_day7": {"region": reg_scores[0][0], "mean": _fmt(reg_scores[0][1])} if reg_scores else None,
            "bottom_region_day7": {"region": reg_scores[-1][0], "mean": _fmt(reg_scores[-1][1])} if reg_scores else None,
        })
    return {"variable_count": len(out), "summaries": out}


def _tool_model_status(ctx: ForecastContext, **_):
    """查询模型运行器状态：设备、模型数、数据是否就绪、SST 来源。"""
    runner = getattr(ctx, "runner", None)
    if runner is None:
        raise ToolError(
            "当前会话没有绑定模型运行器，无法查询或执行推理。"
            "（需要从主界面打开 AI 面板，而不是单独导入本模块）"
        )
    return runner.status()


def _summarize_run(res: dict) -> dict:
    """把推理结果压缩成紧凑摘要，避免把 7×80×80 的大数组塞回模型。"""
    results = res.get("results") or {}
    stats = {}
    for var, arr in results.items():
        arr = np.asarray(arr)
        ocean = arr[arr != 0]
        if ocean.size == 0:
            continue
        d1 = arr[0][arr[0] != 0]
        d7 = arr[-1][arr[-1] != 0]
        stats[var] = {
            "day1_mean": round(float(d1.mean()), 2) if d1.size else None,
            "day7_mean": round(float(d7.mean()), 2) if d7.size else None,
            "min": round(float(ocean.min()), 2),
            "max": round(float(ocean.max()), 2),
        }
    out = {
        "ok_regions": len(res.get("ok", [])),
        "skipped_regions": len(res.get("skipped", [])),
        "elapsed_seconds": res.get("elapsed"),
        "variables": stats,
    }
    if res.get("ok"):
        out["regions_done"] = [o["region"] for o in res["ok"]]
    if res.get("skipped"):
        out["skip_reasons"] = res["skipped"][:5]
    return out


def _tool_predict_regions(ctx: ForecastContext, regions="", max_regions: int = 6, **_):
    """
    真正调用 DTS 小模型执行推理。

    这是让大模型「驱动」小模型的入口：模型提出要预测哪些区域，
    本地加载对应 .model 权重、跑 7 天预报，再把结果推回界面。
    """
    runner = getattr(ctx, "runner", None)
    if runner is None:
        raise ToolError("当前会话没有绑定模型运行器，无法执行推理")

    if isinstance(regions, str):
        selected = [r.strip() for r in regions.replace(";", ",").split(",") if r.strip()]
    elif isinstance(regions, (list, tuple)):
        selected = [str(r).strip() for r in regions if str(r).strip()]
    else:
        selected = []

    limit = max(1, min(int(max_regions), 20))
    res = runner.run(selected or None, limit=limit, progress=getattr(ctx, "progress", None))

    if not res.get("results"):
        reasons = res.get("skipped", [])[:3]
        raise ToolError(f"推理没有产生结果。可能原因：{reasons}")

    # 把结果推回界面，并更新本上下文，方便后续工具继续查询
    if getattr(ctx, "on_results", None):
        try:
            ctx.on_results(res["results"])
        except Exception:
            pass
    ctx.results.update(res["results"])

    return _summarize_run(res)


def _tool_retrieve_cases(ctx: ForecastContext, query: str, k: int = 3, retriever=None, **_):
    """从历史评估记录中检索相似案例（RAG）。"""
    if retriever is None:
        return {"note": "未启用知识检索（无可用知识库）", "documents": []}
    docs = retriever.retrieve(query, k=int(k))
    return {"query": query, "documents": [{"text": d.text, "score": _fmt(d.score, 4)} for d in docs]}


# --------------------------------------------------------------------------
# 注册表
# --------------------------------------------------------------------------
# 参数说明补全表：小模型（7B/14B）选错工具的主因之一是 schema 里只有裸类型、
# 没有语义说明（如 variable 只写 type=string）。这里按参数名统一注入中文说明，
# 让模型明确「该填什么」，实测可显著提升 compare_days / variable_correlation 的命中率。
_PARAM_DOCS = {
    "variable": "要素名，取值必须是：Sea Surface Temperature(海表温度) / "
                "Sea Surface Salinity(盐度) / Sea Surface Density(密度)",
    "variable_a": "第一个要素名，取值：Sea Surface Temperature / Sea Surface Salinity / Sea Surface Density",
    "variable_b": "第二个要素名，取值同上",
    "region": "区域编号，格式为 '行_列'，如 '4_4'、'0_8'；范围 0_0 到 9_9（65 个含海域）",
    "day": "预报时效编号，1=第1天 … 7=第7天",
    "day_from": "起始时效编号（1=第1天）",
    "day_to": "结束时效编号（7=第7天）",
    "order": "排序方向，取值只能是 'highest'（从高到低，最热/最高）或 'lowest'（从低到高，最冷/最低）；用户问『最低/最冷』时用 'lowest'",
    "k": "返回条数",
    "max_regions": "最多推理多少个区域（1–20）",
    "mode": "相关性的计算方式，'space'=空间分布相关，'time'=时间演变相关",
}


def _with_param_docs(parameters: dict) -> dict:
    """给缺说明的参数注入统一语义说明（不覆盖工具自己写的 description）。"""
    params = dict(parameters or {})
    props = params.get("properties") or {}
    new_props = {}
    for name, spec in props.items():
        spec = dict(spec or {})
        if not spec.get("description") and name in _PARAM_DOCS:
            spec["description"] = _PARAM_DOCS[name]
        new_props[name] = spec
    params["properties"] = new_props
    return params


_TOOL_DEFS = [
    {
        "name": "list_variables",
        "description": "列出当前预报结果中包含的所有海洋要素变量及其单位、预报时效。",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "impl": _tool_list_variables,
    },
    {
        "name": "basin_series",
        "description": "获取某个变量在整个预报海域的逐日均值序列（第1天到第7天），用于判断「升还是降 / 走强还是走弱」这类总体趋势。"
                       "当用户说『整体趋势』『未来一周怎么走』『总的来说是升是降』『先别跑模型，只看现有结果的趋势』时，用本工具。"
                       "注意：用户禁止运行模型（如『先别跑模型』）时，本工具是只读查询，可以放心使用；不要调用 predict_regions。",
        "parameters": {
            "type": "object",
            "properties": {"variable": {"type": "string", "description": "变量名，如 海表温度 / SST / 盐度 / 密度（以 list_variables 返回为准，不要填不存在变量）"}},
            "required": ["variable"],
        },
        "impl": _tool_basin_series,
    },
    {
        "name": "region_series",
        "description": "获取指定区域（10×10 划分中的 8×8 瓦片）的逐日均值序列，用于局地分析。"
                       "只要用户的问题里点名了具体区域编号（形如 '4_4'、'9_6'、'0_8'），"
                       "即使问的是『未来一周怎么走』『趋势如何』这类说法，也应优先使用本工具，"
                       "而不是 basin_series（basin_series 只用于整个海域、不指定区域的情况）。",
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {"type": "string"},
                "region": {"type": "string", "description": "区域编号，形如 '4_4'（行_列）"},
            },
            "required": ["variable", "region"],
        },
        "impl": _tool_region_series,
    },
    {
        "name": "spatial_stats",
        "description": "获取某变量在第 N 天的空间统计（海域均值、最大值、最小值、标准差）。day 从 1 开始。"
                       "当用户问『某天的极值/标准差/空间统计是多少』时使用；"
                       "如果用户问的是『哪些区域最高/最低』（要定位到具体区域），请改用 top_regions。",
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {"type": "string"},
                "day": {"type": "integer", "description": "预报时效，1..7"},
            },
            "required": ["variable", "day"],
        },
        "impl": _tool_spatial_stats,
    },
    {
        "name": "top_regions",
        "description": "找出某天均值最高（或最低）的若干区域，用于定位热点/冷点。"
                       "当用户问『哪些区域最热 / 温度最高 / 最低 / 最冷 / 排名前几』时使用本工具；"
                       "如果只是要某一天整体极值与标准差（不关心是哪个区域），才用 spatial_stats。",
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {"type": "string"},
                "day": {"type": "integer", "description": "预报时效，1..7"},
                "k": {"type": "integer", "description": "返回前 k 个区域，默认 5"},
                "order": {"type": "string", "enum": ["highest", "lowest"]},
            },
            "required": ["variable", "day"],
        },
        "impl": _tool_top_regions,
    },
    {
        "name": "compare_days",
        "description": "对比两个预报时效（第X天 vs 第Y天），给出海域平均变化量与最大增减幅度。"
                       "当用户问『第X天和第Y天差多少』『从第1天到第7天平均变化多少』"
                       "『几天之间变化量/增减了多少』时，应使用本工具（而不是 basin_series 或 spatial_stats）。",
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {"type": "string"},
                "day_from": {"type": "integer"},
                "day_to": {"type": "integer"},
            },
            "required": ["variable", "day_from", "day_to"],
        },
        "impl": _tool_compare_days,
    },
    {
        "name": "forecast_summary",
        "description": "一次性获取全部变量的紧凑摘要（第1天/第7天海域均值、变化量、最热与最冷区域）。"
                       "想先了解全局时优先调用它，比逐个变量查询省轮数。",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "impl": _tool_forecast_summary,
    },
    {
        "name": "find_anomalies",
        "description": "在某一天的某个变量上检测异常区域：以中位数和 MAD 为基准，"
                       "找出偏离超过 threshold 倍稳健标准差的区域，返回区域编号与 z 分数。",
        "parameters": {
            "type": "object",
            "properties": {
                "variable": {"type": "string"},
                "day": {"type": "integer", "description": "预报时效，1..7"},
                "threshold": {"type": "number", "description": "z 分数阈值，默认 2.0"},
            },
            "required": ["variable", "day"],
        },
        "impl": _tool_find_anomalies,
    },
    {
        "name": "variable_correlation",
        "description": "计算两个变量之间的相关性。mode=spatial 看空间形态是否同步，"
                       "mode=temporal 看各区域 7 天演变是否同步。返回 Pearson r。",
        "parameters": {
            "type": "object",
            "properties": {
                "variable_a": {"type": "string"},
                "variable_b": {"type": "string"},
                "mode": {"type": "string", "enum": ["spatial", "temporal"]},
            },
            "required": ["variable_a", "variable_b"],
        },
        "impl": _tool_variable_correlation,
    },
    {
        "name": "model_status",
        "description": "查询小模型运行器的状态：推理设备（CPU/GPU）、可用模型数量、"
                       "输入数据是否就绪、SSR/SST 数据来源。想确认「现在能不能跑」时先调用它。",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "impl": _tool_model_status,
    },
    {
        "name": "predict_regions",
        "description": "实际执行 DTS 小模型推理：对指定区域（或自动挑选）跑 7 天预报，"
                       "结果会自动推送到界面并返回紧凑统计。这是唯一会真正运行模型的工具。"
                       "注意它会消耗实际计算时间，单次最多建议 6–8 个区域。",
        "parameters": {
            "type": "object",
            "properties": {
                "regions": {
                    "type": "string",
                    "description": "逗号分隔的区域编号，如 '0_8,4_4'；留空表示由系统挑选",
                },
                "max_regions": {
                    "type": "integer",
                    "description": "最多推理多少个区域（1–20），默认 6",
                },
            },
            "required": [],
        },
        "impl": _tool_predict_regions,
    },
    {
        "name": "retrieve_cases",
        "description": "在历史评估知识库中检索与查询相关的案例（各区域历史误差表现等），用于判断预报可信度。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "自然语言查询"},
                "k": {"type": "integer", "description": "返回条数，默认 3"},
            },
            "required": ["query"],
        },
        "impl": _tool_retrieve_cases,
    },
]


def available_tools():
    """返回 [(名称, 描述)]，供界面渲染工具开关。"""
    return [(d["name"], d["description"]) for d in _TOOL_DEFS]


class ToolRegistry:
    """
    工具注册表：把 OpenAI function-calling 的 schema 与实际实现绑在一起。

    参数:
    enabled : 可选的工具名集合。为 None 表示全部启用；
              界面里可以让用户勾选只开放部分工具，缩窄模型的行动空间。
    policy  : 工具访问策略（调用预算 / 参数上限 / 是否需确认）；
              为 None 时使用 guardrails.DEFAULT_POLICY。
    confirm : 人工确认回调 (tool_name, args) -> bool；
              为 None 时，需确认的工具会被拒绝执行（非交互场景的安全默认）。
    tracer  : 可选的 Tracer，用于记录每次工具调用的耗时与结果规模。
    """

    def __init__(self, ctx: ForecastContext, retriever=None, enabled=None,
                 policy=None, confirm=None, tracer=None):
        self.ctx = ctx
        self.retriever = retriever
        self._tools = {d["name"]: d for d in _TOOL_DEFS}
        self.enabled = set(enabled) if enabled is not None else None
        self.guard = Guard(policy)
        self.confirm = confirm
        self.tracer = tracer

    # ---------------- schema ----------------
    def _is_enabled(self, name: str) -> bool:
        return self.enabled is None or name in self.enabled

    def schemas(self) -> list:
        return [
            {
                "type": "function",
                "function": {
                    "name": d["name"],
                    "description": d["description"],
                    "parameters": _with_param_docs(d["parameters"]),
                },
            }
            for d in _TOOL_DEFS
            if self._is_enabled(d["name"])
        ]

    def names(self) -> list:
        return [n for n in self._tools if self._is_enabled(n)]

    # ---------------- 执行 ----------------
    def call(self, name: str, arguments: dict) -> dict:
        """
        执行工具。所有失败都转成 {"error": ...} 回传给模型，
        让它自行修正参数或换一种问法，而不是让整个对话崩掉。

        执行前会过三层护栏：工具白名单 → 调用预算/参数夹紧 → 人工确认。
        """
        if name not in self._tools:
            return {"error": f"未知工具 {name!r}。可用工具: {', '.join(self.names())}"}
        if not self._is_enabled(name):
            return {"error": f"工具 {name!r} 已被用户禁用。可用工具: {', '.join(self.names())}"}

        # 1) 预算与参数检查
        decision = self.guard.check(name, arguments)
        if not decision.allowed:
            return {"error": decision.reason, "blocked": True}

        # 2) 需要确认的操作用户点头才跑
        pol = self.guard.policy_for(name)
        if pol.requires_confirm and not self._ask_confirm(name, decision.args):
            self.guard.blocked.append({"tool": name, "reason": "denied_by_user"})
            return {"error": f"用户拒绝了 {name} 的执行", "denied_by_user": True}

        self.guard.record(name)
        result = self._execute(name, decision.args)

        if isinstance(result, dict) and "error" not in result and decision.clamped:
            result["_guard_note"] = "部分参数超出上限，已被夹紧"
        return result

    def _ask_confirm(self, name: str, args: dict) -> bool:
        if self.confirm is None:
            # 没有确认通道时，保守拒绝（防止无人值守场景误触发高成本操作）
            return False
        try:
            return bool(self.confirm(name, args))
        except Exception:
            return False

    def _execute(self, name: str, args: dict) -> dict:
        impl = self._tools[name]["impl"]
        span = (self.tracer.span("tool", name, args=args)
                if self.tracer is not None else _null_span())
        try:
            with span as extra:
                try:
                    if name == "retrieve_cases":
                        out = impl(self.ctx, retriever=self.retriever, **(args or {}))
                    else:
                        out = impl(self.ctx, **(args or {}))
                except ToolError as e:
                    out = {"error": str(e)}
                except TypeError as e:
                    out = {"error": f"参数不匹配: {e}"}
                except Exception as e:  # noqa: BLE001
                    out = {"error": f"{type(e).__name__}: {e}"}
                extra["ok"] = "error" not in out
                try:
                    extra["result_size"] = len(json.dumps(out, ensure_ascii=False))
                except Exception:
                    pass
                return out
        except Exception:
            # tracer 自身异常不应影响业务
            if name == "retrieve_cases":
                return impl(self.ctx, retriever=self.retriever, **(args or {}))
            return impl(self.ctx, **(args or {}))
