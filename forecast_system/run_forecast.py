"""
离线批量预报脚本（不依赖 PyQt5，可在命令行直接运行）

用途：在没有 GUI 的机器上，用 regions_models_DTS 里的权重跑一次完整的
      7 天预报，输出 80×80 的逐日场、PNG 图和一份可追溯的运行报告。

用法：
    python run_forecast.py                 # 全部有效区域
    python run_forecast.py --limit 5       # 只跑前 5 个区域（试跑）
    python run_forecast.py --regions 0_8 4_4

设计要点：
  * 输入数据按「环境变量 → 主目录 → 备份目录」回退（见 ocean_models_DTS.resolve_dataset_path），
    主数据目录损坏时仍能跑通，但会打印醒目警告；
  * 任何区域的数据缺失都只跳过该区域并记录原因，不静默填零；
  * 每个区域的实际用时、权重加载匹配情况都写进报告，便于核对。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from ocean_models_DTS import Model_DTS, resolve_dataset_path

# ---------------- 业务常量 ----------------
WINDOW = 21        # 输入历史窗口（天）
HORIZON = 7        # 预报时效（天）
GRID = 80          # 底图边长
TILE = 8           # 单区域边长
MODEL_DIR = "regions_models_DTS"

VARS = ["Sea Surface Density", "Sea Surface Temperature", "Sea Surface Salinity"]
VARS_ZH = {"Sea Surface Density": "密度", "Sea Surface Temperature": "温度", "Sea Surface Salinity": "盐度"}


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

    stacked = np.stack(frames).astype(np.float32)
    note = "备份" if "backup" in sources else "主目录"
    return stacked, note


def build_model_input(region):
    """组装 DTS 的 5 路输入。返回 (tuple 或 None, 说明)。"""
    notes = []

    sst, n1 = read_days("analysed_sst", "step5_sliced/deta", region)
    if sst is None:
        return None, f"温度输入不可用: {n1}"
    notes.append(f"SST={n1}")

    sss, n2 = read_days("sos", "step5_sliced/deta", region)
    if sss is None:
        return None, f"盐度输入不可用: {n2}"
    notes.append(f"SSS={n2}")

    modes = []
    for k in (1, 2, 3):
        m, n3 = read_days("dos", f"step5_sliced/vmd/mode_{k}", region)
        if m is None:
            return None, f"密度 VMD 模态{k} 不可用: {n3}"
        modes.append(m)
    notes.append("SSD-VMD=主目录")

    tensors = tuple(torch.from_numpy(a).unsqueeze(0) for a in (*modes, sst, sss))
    return tensors, " | ".join(notes)


# --------------------------------------------------------------------------
def load_weights(model, model_path):
    """加载权重并返回 (missing, unexpected) 统计。"""
    state = torch.load(model_path, map_location="cpu", weights_only=False)
    clean = {}
    for key, value in state.items():
        clean[key[12:] if key.startswith("Model.model.") else key] = value
    missing, unexpected = model.model.load_state_dict(clean, strict=False)
    return len(missing), len(unexpected)


# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="渤海 DTS 模型离线预报")
    parser.add_argument("--regions", nargs="*", help="指定区域，如 0_8 4_4")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个区域")
    parser.add_argument("--out", default=None, help="输出目录")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"],
                        help="推理设备，默认自动（有 CUDA 用 CUDA）")
    args = parser.parse_args()
    device_arg = args.device

    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)  # 模型内部使用相对路径，必须切到工程根目录

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join("runs", f"forecast_{stamp}")
    os.makedirs(out_dir, exist_ok=True)

    # ---- 扫描可用区域 ----
    model_files = sorted(f for f in os.listdir(MODEL_DIR) if f.endswith(".model"))
    regions = [os.path.splitext(f)[0] for f in model_files]
    if args.regions:
        regions = [r for r in args.regions if r in regions]
    if args.limit:
        regions = regions[: args.limit]

    print("=" * 74)
    print(f"渤海海洋预报 —— DTS 组离线推理")
    print(f"模型目录: {MODEL_DIR}  |  权重 {len(model_files)} 个  |  本次运行 {len(regions)} 个区域")
    device = device_arg or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        print(f"设备: CUDA ({torch.cuda.get_device_name(0)})  |  "
              f"输入窗口 {WINDOW} 天  |  预报时效 {HORIZON} 天  |  网格 {GRID}×{GRID}")
    else:
        print(f"设备: CPU  |  输入窗口 {WINDOW} 天  |  预报时效 {HORIZON} 天  |  网格 {GRID}×{GRID}")
    print(f"输出目录: {out_dir}")
    print("=" * 74)

    # 预检：SST 是否来自备份
    _, sst_src = resolve_dataset_path("analysed_sst", "step5_sliced/mean", "0_8.npy")
    if sst_src == "backup":
        print("⚠  警告：主目录 processed_data/analysed_sst 不可读，SST 将使用备份目录。")
        print("   备份与盐度/密度的时相可能不一致，结果仅用于验证链路，不作科学结论。")
        print()

    combined = {v: np.zeros((HORIZON, GRID, GRID), dtype=np.float32) for v in VARS}
    filled = {v: np.zeros((GRID, GRID), dtype=bool) for v in VARS}

    report = {"started": stamp, "regions_total": len(regions),
              "sst_source": sst_src, "ok": [], "skipped": [], "seconds": {}}
    t_all = time.time()

    for idx, region in enumerate(regions, 1):
        i, j = (int(x) for x in region.split("_"))
        t0 = time.time()

        try:
            inputs, note = build_model_input(region)
            if inputs is None:
                print(f"[{idx:2d}/{len(regions)}] {region}  跳过 —— {note}")
                report["skipped"].append({"region": region, "reason": note})
                continue

            model = Model_DTS(region, mode="legacy", device=device)
            model_path = os.path.join(MODEL_DIR, f"{region}.model")
            n_missing, n_unexpected = load_weights(model, model_path)
            model.eval()

            # 输入张量必须与模型在同一设备上
            on_device = tuple(t.to(device) for t in inputs)

            with torch.no_grad():
                xd, xt, xs = model(*on_device)

            outs = {
                "Sea Surface Density": xd[0].cpu().numpy(),
                "Sea Surface Temperature": xt[0].cpu().numpy(),
                "Sea Surface Salinity": xs[0].cpu().numpy(),
            }
            for v, arr in outs.items():
                if arr.shape != (HORIZON, TILE, TILE):
                    raise ValueError(f"{v} 输出形状异常 {arr.shape}")
                combined[v][:, i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = arr
                filled[v][i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = True

            dt = time.time() - t0
            report["seconds"][region] = round(dt, 2)
            report["ok"].append({"region": region, "inputs": note,
                                 "weight_missing": n_missing, "weight_unexpected": n_unexpected})
            print(f"[{idx:2d}/{len(regions)}] {region}  OK  {dt:5.2f}s  "
                  f"权重缺{n_missing}/多{n_unexpected}  {note}")
        except Exception as e:
            print(f"[{idx:2d}/{len(regions)}] {region}  失败 —— {type(e).__name__}: {e}")
            report["skipped"].append({"region": region, "reason": f"{type(e).__name__}: {e}"})

    total = time.time() - t_all

    # ---- 保存结果 ----
    print()
    for v in VARS:
        np.save(os.path.join(out_dir, f"{v.replace(' ', '_').lower()}_7x80x80.npy"), combined[v])

    report["elapsed_seconds"] = round(total, 2)
    report["regions_ok"] = len(report["ok"])
    report["regions_skipped"] = len(report["skipped"])
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 74)
    print(f"完成：成功 {report['regions_ok']} 个区域，跳过 {report['regions_skipped']} 个，"
          f"总耗时 {total:.1f}s")
    for v in VARS:
        # 0 表示陆地（模型输出已乘陆地掩膜），统计时排除
        ocean = combined[v] != 0
        vals = combined[v][ocean]
        if vals.size:
            per_day = [f"{combined[v][d][combined[v][d] != 0].mean():.2f}"
                       if ocean[d].any() else "--" for d in range(HORIZON)]
            print(f"  {VARS_ZH[v]:4} 海域格点 {int(ocean[0].sum()):5d}/天  "
                  f"范围 [{vals.min():.2f}, {vals.max():.2f}]  均值 {vals.mean():.2f}")
            print(f"       逐日均值: {'  '.join(per_day)}")
        else:
            print(f"  {VARS_ZH[v]:4} 无有效数据")
    print(f"结果目录: {os.path.abspath(out_dir)}")
    print("=" * 74)

    # ---- 出图 ----
    try:
        render(out_dir, combined)
        print("图表已生成。")
    except Exception as e:
        print(f"出图失败（不影响结果）: {type(e).__name__}: {e}")

    return 0 if report["regions_ok"] else 1


def render(out_dir, combined):
    """把 3 个变量 × 7 天画成一张总览图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(VARS), HORIZON, figsize=(2.0 * HORIZON, 2.0 * len(VARS)))
    for r, v in enumerate(VARS):
        data = combined[v]
        ocean = data[data != 0]
        vmin = float(ocean.min()) if ocean.size else 0.0
        vmax = float(ocean.max()) if ocean.size else 1.0
        for d in range(HORIZON):
            ax = axes[r][d]
            field = np.where(data[d] == 0, np.nan, data[d])
            im = ax.imshow(field, origin="lower", cmap="RdYlBu_r", vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"Day {d + 1}", fontsize=9)
            if d == 0:
                ax.set_ylabel(VARS_ZH[v], fontsize=10)
        fig.colorbar(im, ax=axes[r][:].tolist(), shrink=0.8, pad=0.01)
    fig.suptitle("BOHAI 7-day forecast (DTS group) — 80x80 grid, 10x10 tiles", fontsize=11)
    fig.savefig(os.path.join(out_dir, "forecast_overview.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
