"""
端到端验收脚本 —— 从头复现「数据 → 模型 → 界面 → AI」全流程

用法（Windows / Anaconda）：
    set PATH=D:\Anaconda\Library\bin;%PATH%
    set KMP_DUPLICATE_LIB_OK=TRUE
    set QT_QPA_PLATFORM=offscreen
    set DEEPSEEK_API_KEY=sk-...
    python e2e_check.py                 # 全流程
    python e2e_check.py --skip-ai       # 跳过真实 API 调用
    python e2e_check.py --regions 4      # 只跑 4 个区域

设计原则：
  * 每个阶段独立 try/except，一个阶段失败不影响后续阶段的观测；
  * 最后输出汇总表，明确「通过 / 失败 / 跳过」及原因；
  * 不写入任何业务数据，只读；
  * 界面用 QT_QPA_PLATFORM=offscreen 在无显示器环境构造，不需要真的弹窗。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

RESULTS = []  # [(阶段, 状态, 说明)]


def record(stage, status, detail=""):
    RESULTS.append((stage, status, detail))
    icon = {"PASS": "✓", "FAIL": "✗", "SKIP": "-", "WARN": "!"}.get(status, "?")
    print(f"[{icon}] {status:4} | {stage}" + (f" —— {detail}" if detail else ""))
    return status == "PASS"


def stage(fn):
    """装饰器：把每个阶段的异常收敛成 FAIL 记录。"""
    def wrapper(*a, **kw):
        name = fn.__name__.replace("stage_", "").replace("_", " ")
        try:
            return fn(*a, **kw)
        except Exception as e:
            record(name, "FAIL", f"{type(e).__name__}: {e}")
            traceback.print_exc()
            return None
    return wrapper


# ==========================================================================
# 阶段 1：依赖
# ==========================================================================
@stage
def stage_1_dependencies():
    mods = ["numpy", "scipy", "matplotlib", "xarray", "PyQt5", "torch", "vmdpy", "cartopy"]
    missing = []
    for m in mods:
        try:
            __import__(m)
        except Exception as e:
            missing.append(f"{m}({type(e).__name__})")
    opt = []
    for m in ("netCDF4", "copernicusmarine"):
        try:
            __import__(m)
        except Exception:
            opt.append(m)
    detail = "核心依赖齐全"
    if opt:
        detail += f"；可选缺失: {', '.join(opt)}"
    if missing:
        record("1.依赖", "FAIL", "缺失: " + ", ".join(missing))
        return False
    return record("1.依赖", "PASS", detail)


# ==========================================================================
# 阶段 2：数据资产
# ==========================================================================
@stage
def stage_2_data():
    import glob
    from ocean_models_DTS import resolve_dataset_path

    models = glob.glob(os.path.join("regions_models_DTS", "*.model"))
    if not models:
        return record("2.数据-模型", "FAIL", "regions_models_DTS 下没有 .model")

    # 抽查若干区域的 5 类依赖
    regions = [os.path.splitext(os.path.basename(p))[0] for p in models[:5]]
    checks = {"sst": 0, "sss": 0, "ssd": 0, "mask": 0, "txt": 0}
    for r in regions:
        for key, var, tail in (
            ("sst", "analysed_sst", "step5_sliced/mean"),
            ("sss", "sos", "step5_sliced/mean"),
            ("ssd", "dos", "step5_sliced/mean"),
        ):
            _, src = resolve_dataset_path(var, tail, f"{r}.npy")
            if src != "missing":
                checks[key] += 1
        if os.path.exists(os.path.join("land_mask", "step5_sliced", f"{r}.npy")):
            checks["mask"] += 1
        if os.path.exists(os.path.join("TXT_DTS", "ssd_BOHAI_turned_det_min_sliced_8", f"{r}_SSD_A.txt")):
            checks["txt"] += 1

    n = len(regions)
    detail = f"模型 {len(models)} 个；抽查 {n} 个区域: " + ", ".join(
        f"{k}={v}/{n}" for k, v in checks.items())
    ok = all(v == n for v in checks.values())
    record("2.数据-模型", "PASS" if ok else "FAIL", detail)

    # 输入切片（21 天）
    from run_forecast import read_days
    arr, note = read_days("dos", "step5_sliced/vmd/mode_1", regions[0])
    record("2.数据-输入", "PASS" if arr is not None else "FAIL",
           f"区域 {regions[0]} 密度VMD1: {arr.shape if arr is not None else note}")
    return ok


# ==========================================================================
# 阶段 3：无头构造 GUI
# ==========================================================================
@stage
def stage_3_gui():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)

    import Main_test as M
    t0 = time.time()
    win = M.MarineApp()
    cost = time.time() - t0

    tabs = [win.tab_widget.tabText(i) for i in range(win.tab_widget.count())]
    record("3.界面-主窗口", "PASS", f"{cost:.1f}s 构造；{len(tabs)} 个 Tab: {tabs}")

    has_pred = getattr(win, "model_prediction_tab", None) is not None
    record("3.界面-预测页", "PASS" if has_pred else "FAIL",
           "ModelPredictionWidget 已挂载" if has_pred else "未找到")

    ai = getattr(win, "ai_dock", None)
    record("3.界面-AI面板", "PASS" if ai is not None else "FAIL",
           "AIAssistantDock 已挂载" if ai is not None else "未挂载（llm 模块导入失败？）")
    return app, win


# ==========================================================================
# 阶段 4：数据扫描 + 预测
# ==========================================================================
@stage
def stage_4_predict(win, limit=4):
    widget = win.model_prediction_tab
    t0 = time.time()
    widget.scan_available_dates_and_regions()
    cost = time.time() - t0

    record("4.扫描-日期区域", "PASS" if widget.valid_regions else "FAIL",
           f"{cost:.1f}s；有效区域 {len(widget.valid_regions)} 个，可用日期 {len(widget.available_dates)} 个")

    if not widget.valid_regions:
        record("4.预测", "SKIP", "无有效区域，无法预测（通常是 analysed_sst 目录损坏导致扫描失败）")
        return None

    regions = widget.valid_regions[:limit]
    dates = widget.available_dates

    from model_prediction_widget import PredictionThread
    result = {}
    error = {}

    def on_ok(res, group):
        result["data"] = res
        result["group"] = group

    def on_fail(msg, group):
        error["msg"] = msg

    thread = PredictionThread(widget.output_dir, dates, regions, 1,
                              widget.region_model_dir_dts, widget.region_model_dir_cop)
    thread.progress_signal.connect(lambda m: None)
    thread.finished_signal.connect(on_ok)
    thread.failed_signal.connect(on_fail)
    t0 = time.time()
    thread.run()          # 同步执行，避免依赖 Qt 事件循环
    cost = time.time() - t0

    if "data" in result and result["data"]:
        keys = list(result["data"].keys())
        shapes = {k: v.shape for k, v in result["data"].items()}
        record("4.预测", "PASS", f"{len(regions)} 区域 {cost:.1f}s；输出 {keys}")
        record("4.预测-形状", "PASS" if all(s == (7, 80, 80) for s in shapes.values()) else "FAIL",
               str(shapes))

        # 回填到控件，模拟点击完成
        widget.prediction_completed(result["data"], 1)
        record("4.回填-控件", "PASS" if widget.complete_prediction_group1 else "FAIL",
               f"complete_prediction_group1 变量数: {len(widget.complete_prediction_group1)}")
        return result["data"]

    record("4.预测", "FAIL", error.get("msg", "未知原因"))
    return None


# ==========================================================================
# 阶段 5：绘图
# ==========================================================================
@stage
def stage_5_plot(win):
    widget = win.model_prediction_tab
    if not widget.complete_prediction_group1:
        return record("5.绘图", "SKIP", "无预测结果可绘制")
    t0 = time.time()
    widget.update_all_plots()
    cost = time.time() - t0
    record("5.绘图", "PASS", f"{cost:.1f}s；{len(widget.result_tabs)} 个画布已刷新")
    return True


# ==========================================================================
# 阶段 6：AI 层
# ==========================================================================
@stage
def stage_6_ai(win, predict_results, skip_ai=False):
    from llm import LLMConfig, LLMClient, ForecastContext, ForecastAgent, build_default_index

    widget = win.model_prediction_tab
    results = predict_results or widget.complete_prediction_group1
    if not results:
        return record("6.AI-上下文", "SKIP", "无预测结果，AI 面板会提示「请先预测」")

    ctx = ForecastContext(results, regions=widget.valid_regions)
    record("6.AI-上下文", "PASS", f"变量 {len(ctx.variables)} 个，区域 {len(ctx.regions)} 个")

    # 6.1 工具
    from llm.tools import ToolRegistry
    reg = ToolRegistry(ctx)
    out = reg.call("basin_series", {"variable": "海表温度"})
    ok = "day_1_to_day_7_mean" in out
    record("6.AI-工具", "PASS" if ok else "FAIL",
           f"basin_series → {str(out)[:90]}")

    # 6.2 RAG
    idx = build_default_index(os.path.join(os.path.dirname(HERE), "PYQTUIv7"))
    hits = idx.retrieve("区域误差 可信度", k=3)
    record("6.AI-RAG", "PASS" if hits else "FAIL",
           f"知识库 {len(idx.documents)} 条，命中 {len(hits)} 条: {hits[0].text[:50] if hits else ''}")

    # 6.3 真实 LLM
    cfg = LLMConfig.from_env()
    if skip_ai:
        return record("6.AI-模型调用", "SKIP", "--skip-ai 指定跳过")
    if not cfg.is_configured():
        return record("6.AI-模型调用", "SKIP", "未设置 DEEPSEEK_API_KEY")

    client = LLMClient(cfg)
    t0 = time.time()
    res = client.chat([
        {"role": "system", "content": "只回答一个词：正常"},
        {"role": "user", "content": "连通性测试"},
    ])
    record("6.AI-连通", "PASS" if res.text else "FAIL",
           f"{time.time()-t0:.1f}s 模型回复: {res.text[:40]!r}")

    # 6.4 完整 Agent（带工具调用）
    t0 = time.time()
    agent = ForecastAgent(client, ctx, retriever=idx)
    ans = agent.ask("未来 7 天渤海海表温度的总体趋势是升还是降？用一两句话回答。")
    cost = time.time() - t0
    record("6.AI-Agent", "PASS" if ans.answer else "FAIL",
           f"{cost:.1f}s，{len(ans.steps)} 次工具调用，轮数 {ans.rounds}")
    print("\n---- Agent 回答 ----")
    print(ans.answer[:600])
    print("---- 工具轨迹 ----")
    print(ans.transcript()[:600])
    print("--------------------\n")
    return ans


# ==========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ai", action="store_true")
    parser.add_argument("--regions", type=int, default=4)
    args = parser.parse_args()

    print("=" * 78)
    print("渤海预报系统 端到端验收")
    print(f"工作目录: {os.getcwd()}")
    print(f"平台: {os.environ.get('QT_QPA_PLATFORM')} | AI: {'跳过' if args.skip_ai else '启用'}")
    print("=" * 78)

    stage_1_dependencies()
    print("-" * 78)
    stage_2_data()
    print("-" * 78)

    gui = stage_3_gui()
    if gui:
        app, win = gui
        print("-" * 78)
        preds = stage_4_predict(win, limit=args.regions)
        print("-" * 78)
        stage_5_plot(win)
        print("-" * 78)
        stage_6_ai(win, preds, skip_ai=args.skip_ai)

    print("=" * 78)
    n_pass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    n_fail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    n_skip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f"汇总：通过 {n_pass} | 失败 {n_fail} | 跳过 {n_skip}")
    if n_fail:
        print("\n失败项：")
        for name, s, d in RESULTS:
            if s == "FAIL":
                print(f"  ✗ {name} —— {d}")
    print("=" * 78)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
