"""
模型运行器（供 GUI、命令行、AI Agent 共用）

把「读 21 天输入 → 构造模型 → 加载权重 → 推理 7 天 → 拼回 80×80」这套流程
封装成一个可复用的对象，避免 GUI、run_forecast.py、AI 工具各写一份。

典型用法：

    runner = ForecastRunner()
    print(runner.status())
    out = runner.run(["0_8", "4_4"], limit=4)
    out["results"]["Sea Surface Temperature"]   # (7, 80, 80)
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from ocean_models_DTS import Model_DTS, resolve_dataset_path

# ---------------- 业务常量 ----------------
WINDOW = 21     # 输入历史窗口（天）
HORIZON = 7     # 预报时效（天）
GRID = 80       # 底图边长
TILE = 8        # 单区域边长

DTS_VARS = ["Sea Surface Density", "Sea Surface Temperature", "Sea Surface Salinity"]


def resolve_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# 数据读取
# --------------------------------------------------------------------------
def read_days(var_name, tail, region, prefix=""):
    """
    读取某变量某区域最近 WINDOW 天的 (8,8) 切片，堆成 (T,8,8)。

    返回 (array 或 None, 说明)。任何一天缺失都返回 None，绝不填零。
    """
    frames, sources = [], set()
    for day in range(1, WINDOW + 1):
        fname = f"{prefix}day_{day:03d}.npy"
        path, src = resolve_dataset_path(var_name, tail, os.path.join(region, fname))
        if src == "missing":
            return None, f"缺少 {var_name}/{tail}/{region}/{fname}"
        arr = np.load(path)
        if arr.shape != (TILE, TILE):
            return None, f"{path} 形状为 {arr.shape}，期望 ({TILE},{TILE})"
        frames.append(arr)
        sources.add(src)
    return np.stack(frames).astype(np.float32), ("备份" if "backup" in sources else "主目录")


def build_model_input(region):
    """组装 DTS 的 5 路输入。返回 (tuple 或 None, 说明)。"""
    sst, n1 = read_days("analysed_sst", "step5_sliced/deta", region)
    if sst is None:
        return None, f"温度输入不可用: {n1}"
    sss, n2 = read_days("sos", "step5_sliced/deta", region)
    if sss is None:
        return None, f"盐度输入不可用: {n2}"
    modes = []
    for k in (1, 2, 3):
        m, n3 = read_days("dos", f"step5_sliced/vmd/mode_{k}", region)
        if m is None:
            return None, f"密度 VMD 模态{k} 不可用: {n3}"
        modes.append(m)
    tensors = tuple(torch.from_numpy(a).unsqueeze(0) for a in (*modes, sst, sss))
    return tensors, f"SST={n1} | SSS={n2} | SSD-VMD=主目录"


def load_weights(model, model_path):
    """加载权重并返回 (missing, unexpected) 数量。"""
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    clean = {}
    for key, value in state.items():
        clean[key[12:] if key.startswith("Model.model.") else key] = value
    missing, unexpected = model.model.load_state_dict(clean, strict=False)
    return len(missing), len(unexpected)


# --------------------------------------------------------------------------
class ForecastRunner:
    """
    DTS 模型批量推理。

    参数:
    model_dir : 权重目录，默认 regions_models_DTS
    device    : torch 设备；None 时自动选择
    """

    def __init__(self, model_dir: str = "regions_models_DTS", device=None):
        self.model_dir = model_dir
        self.device = torch.device(device) if device is not None else resolve_device()
        self.last_run = None

    # ---------------- 状态 ----------------
    def available_regions(self):
        try:
            return sorted(
                os.path.splitext(f)[0]
                for f in os.listdir(self.model_dir)
                if f.endswith(".model")
            )
        except OSError:
            return []

    def status(self) -> dict:
        """给 AI / 界面用的只读状态快照。"""
        regions = self.available_regions()
        # 抽一个区域探测数据可用性
        probe = None
        if regions:
            probe = regions[0]
            _, src = resolve_dataset_path("analysed_sst", "step5_sliced/mean", f"{probe}.npy")
            sst_source = src
            inputs, note = build_model_input(probe)
            data_ready = inputs is not None
        else:
            sst_source, data_ready, note = "missing", False, "没有模型文件"

        return {
            "device": str(self.device),
            "model_dir": self.model_dir,
            "model_count": len(regions),
            "regions_sample": regions[:12],
            "sst_source": sst_source,
            "data_ready": data_ready,
            "probe_note": note,
            "window_days": WINDOW,
            "horizon_days": HORIZON,
        }

    # ---------------- 推理 ----------------
    def run(self, regions=None, limit: int = 8, progress=None) -> dict:
        """
        对指定区域批量推理。

        参数:
        regions  : 区域列表（如 ["0_8","4_4"]）；None/空表示按可用列表取前 limit 个
        limit    : 最多跑多少个区域，防止一次调用太久
        progress : 可选回调 (已完成, 总数, 当前区域)

        返回:
        {"results": {变量: (7,80,80)}, "ok": [...], "skipped": [...], "seconds": {...}}
        """
        avail = self.available_regions()
        if not avail:
            return {"results": {}, "ok": [], "skipped": [{"region": "-", "reason": "没有模型文件"}],
                    "seconds": {}, "error": "model_dir 下没有 .model 文件"}

        wanted = [r for r in (regions or avail) if r in avail]
        dropped = [r for r in (regions or []) if r not in avail]
        wanted = wanted[: max(1, int(limit))]

        combined = {v: np.zeros((HORIZON, GRID, GRID), dtype=np.float32) for v in DTS_VARS}
        filled = {v: np.zeros((GRID, GRID), dtype=bool) for v in DTS_VARS}
        ok, skipped, seconds = [], [], {}

        t_all = time.time()
        for idx, region in enumerate(wanted, 1):
            if progress:
                try:
                    progress(idx, len(wanted), region)
                except Exception:
                    pass
            t0 = time.time()
            try:
                inputs, note = build_model_input(region)
                if inputs is None:
                    skipped.append({"region": region, "reason": note})
                    continue

                model = Model_DTS(region, mode="legacy", device=str(self.device))
                n_miss, n_unexp = load_weights(model, os.path.join(self.model_dir, f"{region}.model"))
                model.eval()

                with torch.no_grad():
                    xd, xt, xs = model(*inputs)

                i, j = (int(x) for x in region.split("_"))
                outs = {
                    "Sea Surface Density": xd[0].cpu().numpy(),
                    "Sea Surface Temperature": xt[0].cpu().numpy(),
                    "Sea Surface Salinity": xs[0].cpu().numpy(),
                }
                for var, arr in outs.items():
                    combined[var][:, i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = arr
                    filled[var][i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = True

                seconds[region] = round(time.time() - t0, 2)
                ok.append({"region": region, "inputs": note,
                           "weight_missing": n_miss, "weight_unexpected": n_unexp})
            except Exception as e:  # noqa: BLE001
                skipped.append({"region": region, "reason": f"{type(e).__name__}: {e}"})

        if dropped:
            skipped.extend({"region": r, "reason": "该区域没有对应模型文件"} for r in dropped)

        self.last_run = {
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "ok": len(ok), "skipped": len(skipped),
            "seconds": round(time.time() - t_all, 2),
        }

        return {
            "results": combined if ok else {},
            "ok": ok,
            "skipped": skipped,
            "seconds": seconds,
            "elapsed": round(time.time() - t_all, 2),
        }

    # ---------------- 摘要 ----------------
    @staticmethod
    def summarize(result: dict) -> dict:
        """把 run() 的结果压缩成适合喂给大模型的紧凑摘要。"""
        res = result.get("results") or {}
        summary = {"ok_regions": len(result.get("ok", [])),
                   "skipped_regions": len(result.get("skipped", [])),
                   "elapsed_seconds": result.get("elapsed")}
        stats = {}
        for var, arr in res.items():
            ocean = arr[arr != 0]
            if ocean.size:
                stats[var] = {
                    "day1_mean": round(float(arr[0][arr[0] != 0].mean()), 2) if (arr[0] != 0).any() else None,
                    "day7_mean": round(float(arr[-1][arr[-1] != 0].mean()), 2) if (arr[-1] != 0).any() else None,
                    "min": round(float(ocean.min()), 2),
                    "max": round(float(ocean.max()), 2),
                }
        summary["variables"] = stats
        if result.get("skipped"):
            summary["skip_reasons"] = result["skipped"][:5]
        return summary
