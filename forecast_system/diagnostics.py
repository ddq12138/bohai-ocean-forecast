"""
模型行为诊断（不需要未来真值也能做的检验）

背景
----
做预报精度评估必须有「未来 7 天的真值」，而当前数据只到 day_021，
拿不到预测期观测，所以**无法计算 RMSE**。与其编数字，不如做几个
不依赖未来真值、但同样能暴露问题的诊断：

  1. 距平幅度比  —— 预测出的距平幅度 / 观测距平幅度
     如果远小于 1，说明模型基本在输出气候态，几乎没有预报能力。

  2. 逐日变化量  —— |pred[d+1] − pred[d]| 的均值
     如果接近 0，说明模型 7 天输出几乎不变（"一条直线"）。

  3. 空间梯度    —— |∂x| + |∂y| 的均值
     如果远小于观测，说明模型过度平滑，丢失了锋面/梯度结构。

这三项都能直接回答面试官那句：「你怎么证明模型不是在输出气候态？」

用法:
    python diagnostics.py --regions 12
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_runtime import DTS_VARS, ForecastRunner, build_model_input, load_weights
from ocean_models_DTS import Model_DTS, resolve_dataset_path

import torch


def observed_anomaly(region, var_dir="dos"):
    """读观测距平（21 天，8×8），用于和预测的距平幅度对比。"""
    frames = []
    for day in range(1, 22):
        path, src = resolve_dataset_path(var_dir, "step5_sliced/deta",
                                         os.path.join(region, f"day_{day:03d}.npy"))
        if src == "missing":
            return None
        frames.append(np.load(path))
    return np.stack(frames).astype(np.float32)


def spatial_gradient_mean(arr):
    """二维场的平均梯度幅值（只统计海洋格点）。"""
    ocean = arr != 0
    if ocean.sum() < 4:
        return None
    gx = np.abs(np.diff(arr, axis=1))
    gy = np.abs(np.diff(arr, axis=0))
    mx = (ocean[:, 1:] & ocean[:, :-1])
    my = (ocean[1:, :] & ocean[:-1, :])
    vals = []
    if mx.any():
        vals.append(gx[mx].mean())
    if my.any():
        vals.append(gy[my].mean())
    return float(np.mean(vals)) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", type=int, default=12, help="抽样多少个区域")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)

    runner = ForecastRunner()
    avail = runner.available_regions()
    if not avail:
        print("没有模型文件")
        return 1

    # 均匀抽样，覆盖面更广
    step = max(1, len(avail) // args.regions)
    sample = avail[::step][: args.regions]

    print("=" * 78)
    print(f"模型行为诊断 | 抽样 {len(sample)} 个区域（共 {len(avail)} 个）")
    print(f"设备: {runner.device}")
    print("=" * 78)

    rows = []
    for region in sample:
        try:
            inputs, note = build_model_input(region)
            if inputs is None:
                print(f"  {region}: 跳过（{note}）")
                continue
            model = Model_DTS(region, mode="legacy", device=str(runner.device))
            load_weights(model, os.path.join(runner.model_dir, f"{region}.model"))
            model.eval()
            with torch.no_grad():
                xd, xt, xs = model(*inputs)

            preds = {
                "Sea Surface Density": xd[0].cpu().numpy(),
                "Sea Surface Temperature": xt[0].cpu().numpy(),
                "Sea Surface Salinity": xs[0].cpu().numpy(),
            }

            # 观测侧：密度用 VMD 模态和，温度/盐度用 deta
            obs_map = {
                "Sea Surface Density": "dos",
                "Sea Surface Temperature": "analysed_sst",
                "Sea Surface Salinity": "sos",
            }

            for var, pred in preds.items():
                mean_path, _ = resolve_dataset_path(
                    obs_map[var], "step5_sliced/mean", f"{region}.npy")
                mean_field = np.load(mean_path)
                obs = observed_anomaly(region, obs_map[var])

                mask = pred[0] != 0
                if mask.sum() == 0 or obs is None:
                    continue

                pred_anom = pred - mean_field[None, :, :]
                pred_anom_std = float(pred_anom[:, mask].std())
                obs_anom_std = float(obs[:, mask].std())
                ratio = pred_anom_std / obs_anom_std if obs_anom_std > 1e-9 else float("nan")

                d2d = float(np.abs(np.diff(pred, axis=0))[:, mask].mean())
                obs_d2d = float(np.abs(np.diff(obs, axis=0))[:, mask].mean())

                grad = spatial_gradient_mean(pred[-1])
                obs_grad = spatial_gradient_mean(obs[-1])

                rows.append({
                    "region": region, "var": var,
                    "pred_anom_std": pred_anom_std,
                    "obs_anom_std": obs_anom_std,
                    "ratio": ratio,
                    "d2d": d2d, "obs_d2d": obs_d2d,
                    "grad": grad, "obs_grad": obs_grad,
                })
            print(f"  {region}: OK")
        except Exception as e:  # noqa: BLE001
            print(f"  {region}: 失败 {type(e).__name__}: {e}")

    if not rows:
        print("没有有效样本")
        return 1

    print()
    print("=" * 78)
    print("汇总（数值为各区域中位数，避免极端值干扰）")
    print("=" * 78)
    print(f"{'变量':<28}{'距平幅度比':>12}{'逐日变化':>12}{'空间梯度':>12}")
    print("-" * 78)
    summary = {}
    for var in DTS_VARS:
        sub = [r for r in rows if r["var"] == var]
        if not sub:
            continue
        ratio = float(np.nanmedian([r["ratio"] for r in sub]))
        d2d = float(np.nanmedian([r["d2d"] for r in sub]))
        obs_d2d = float(np.nanmedian([r["obs_d2d"] for r in sub]))
        grad = float(np.nanmedian([r["grad"] for r in sub]))
        obs_grad = float(np.nanmedian([r["obs_grad"] for r in sub]))
        summary[var] = dict(ratio=ratio, d2d=d2d, obs_d2d=obs_d2d,
                            grad=grad, obs_grad=obs_grad, n=len(sub))
        print(f"{var:<28}{ratio:>12.3f}{d2d:>12.4f}{grad:>12.4f}")
        print(f"{'  （观测对照）':<28}{'1.000':>12}{obs_d2d:>12.4f}{obs_grad:>12.4f}")

    print()
    print("解读：")
    for var, s in summary.items():
        if s["ratio"] < 0.3:
            verdict = "距平幅度不足观测的30% —— 模型基本在输出气候态"
        elif s["ratio"] < 0.7:
            verdict = "距平被明显压缩 —— 过度平滑"
        else:
            verdict = "距平幅度接近观测"
        print(f"  {var}: {verdict}（ratio={s['ratio']:.3f}, n={s['n']}）")

    out = os.path.join("runs", "diagnostics.txt")
    os.makedirs("runs", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"抽样 {len(sample)} 区域\n")
        for var, s in summary.items():
            f.write(f"{var}: ratio={s['ratio']:.3f} d2d={s['d2d']:.4f} "
                    f"obs_d2d={s['obs_d2d']:.4f} grad={s['grad']:.4f} obs_grad={s['obs_grad']:.4f}\n")
    print(f"\n结果已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
