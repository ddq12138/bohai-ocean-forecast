"""
大模型接入层 —— 工具（function calling）

把「预报结果」包装成一组可被大模型调用的函数。模型自己决定调用哪个工具、
传什么参数，而不是让应用把所有数字塞进 prompt。这样：
  * prompt 体积从「6 变量 × 7 天 × 6400 格点」降到几百 token；
  * 模型可以按需多轮追问（先看总量，再下钻到某区域）；
  * 每个数字都可追溯到具体工具调用，便于核对与调试。
"""

from __future__ import annotations

import numpy as np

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
    """一次预测结果的只读视图，供各工具查询。"""

    def __init__(self, results: dict, regions=None, max_lead_day: int = 7):
        self.results = {k: np.asarray(v, dtype=float) for k, v in (results or {}).items()}
        self.regions = list(regions or [])
        self.max_lead_day = max_lead_day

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


def _tool_retrieve_cases(ctx: ForecastContext, query: str, k: int = 3, retriever=None, **_):
    """从历史评估记录中检索相似案例（RAG）。"""
    if retriever is None:
        return {"note": "未启用知识检索（无可用知识库）", "documents": []}
    docs = retriever.retrieve(query, k=int(k))
    return {"query": query, "documents": [{"text": d.text, "score": _fmt(d.score, 4)} for d in docs]}


# --------------------------------------------------------------------------
# 注册表
# --------------------------------------------------------------------------
_TOOL_DEFS = [
    {
        "name": "list_variables",
        "description": "列出当前预报结果中包含的所有海洋要素变量及其单位、预报时效。",
        "parameters": {"type": "object", "properties": {}, "required": []},
        "impl": _tool_list_variables,
    },
    {
        "name": "basin_series",
        "description": "获取某个变量在整个预报海域的逐日均值序列（第1天到第7天）。适合先看总体趋势。",
        "parameters": {
            "type": "object",
            "properties": {"variable": {"type": "string", "description": "变量名，如 海表温度 / SST / Chlorophyll"}},
            "required": ["variable"],
        },
        "impl": _tool_basin_series,
    },
    {
        "name": "region_series",
        "description": "获取指定区域（10×10 划分中的 8×8 瓦片）的逐日均值序列，用于局地分析。",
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
        "description": "获取某变量在第 N 天的空间统计（均值、极值、标准差）。day 从 1 开始。",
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
        "description": "找出某天均值最高（或最低）的若干区域，用于定位热点/冷点。",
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
        "description": "比较两个预报时效之间的空间变化，给出平均变化与最大增减。",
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


class ToolRegistry:
    """工具注册表：把 OpenAI function-calling 的 schema 与实际实现绑在一起。"""

    def __init__(self, ctx: ForecastContext, retriever=None):
        self.ctx = ctx
        self.retriever = retriever
        self._tools = {d["name"]: d for d in _TOOL_DEFS}

    # ---------------- schema ----------------
    def schemas(self) -> list:
        return [
            {
                "type": "function",
                "function": {
                    "name": d["name"],
                    "description": d["description"],
                    "parameters": d["parameters"],
                },
            }
            for d in _TOOL_DEFS
        ]

    def names(self) -> list:
        return list(self._tools.keys())

    # ---------------- 执行 ----------------
    def call(self, name: str, arguments: dict) -> dict:
        """
        执行工具。异常一律转成 {"error": ...} 回传给模型，
        让模型自行修正参数或换一种问法，而不是让整个对话崩掉。
        """
        if name not in self._tools:
            return {"error": f"未知工具 {name!r}。可用工具: {', '.join(self.names())}"}
        impl = self._tools[name]["impl"]
        try:
            if name == "retrieve_cases":
                return impl(self.ctx, retriever=self.retriever, **(arguments or {}))
            return impl(self.ctx, **(arguments or {}))
        except ToolError as e:
            return {"error": str(e)}
        except TypeError as e:
            return {"error": f"参数不匹配: {e}"}
        except Exception as e:  # 工具内部异常不向外扩散
            return {"error": f"{type(e).__name__}: {e}"}
