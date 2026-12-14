"""
大模型接入层 —— PyQt 聊天面板

以 QDockWidget 形式挂在主窗口右侧，提供：

  * 流式输出（回答逐字出现，工具调用照常执行）
  * 一键解读：让模型自行决定查什么
  * 周报生成：把 6 个变量 + 异常区域 + 可信度评估拼成结构化 Markdown
  * 设置：切换服务商 / 模型 / 温度，勾选开放给模型的工具
  * 会话保存与加载（JSON）
  * 导出 Markdown 报告
  * 停止、清空

面板不直接依赖 torch：预报结果通过回调从主窗口取，
因此即使没装 PyTorch 也能打开面板（只是提示没有可分析的结果）。
"""

from __future__ import annotations

import datetime
import html
import json
import os
import threading

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QDockWidget,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .agent import ForecastAgent
from .client import LLMClient
from .config import PROVIDER_PRESETS, LLMConfig
from .prompts import build_explain_prompt
from .rag import build_default_index
from .tracing import Tracer
from .tools import ForecastContext, available_tools


# ==========================================================================
# 设置对话框
# ==========================================================================
class LLMSettingsDialog(QDialog):
    """切换服务商 / 模型 / 温度，并勾选开放给模型的工具。"""

    def __init__(self, config: LLMConfig, enabled_tools, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI 助手设置")
        self.resize(460, 520)
        self._config = config

        root = QVBoxLayout(self)

        # ---- 服务商与模型 ----
        api_group = QGroupBox("模型与服务商")
        form = QFormLayout(api_group)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(list(PROVIDER_PRESETS.keys()))
        idx = self.provider_combo.findText(config.provider)
        self.provider_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.provider_combo.currentTextChanged.connect(self._on_provider_changed)
        form.addRow("服务商", self.provider_combo)

        self.base_url_edit = QLineEdit(config.base_url)
        form.addRow("接口地址", self.base_url_edit)

        self.model_edit = QLineEdit(config.model)
        form.addRow("模型名", self.model_edit)

        self.temp_spin = QDoubleSpinBox()
        self.temp_spin.setRange(0.0, 2.0)
        self.temp_spin.setSingleStep(0.1)
        self.temp_spin.setValue(config.temperature)
        form.addRow("温度(temperature)", self.temp_spin)

        self.max_tokens_spin = QDoubleSpinBox()
        self.max_tokens_spin.setDecimals(0)
        self.max_tokens_spin.setRange(256, 8192)
        self.max_tokens_spin.setSingleStep(256)
        self.max_tokens_spin.setValue(config.max_tokens)
        form.addRow("最大输出 token", self.max_tokens_spin)

        self.key_label = QLabel()
        self.key_label.setWordWrap(True)
        form.addRow("密钥状态", self.key_label)

        root.addWidget(api_group)

        # ---- 工具开关 ----
        tool_group = QGroupBox("开放给模型的工具")
        tool_layout = QVBoxLayout(tool_group)
        hint = QLabel("取消勾选可缩窄模型的行动空间（例如只让它做只读查询）")
        hint.setWordWrap(True)
        hint.setProperty("role", "hint")
        tool_layout.addWidget(hint)

        self.tool_list = QListWidget()
        for name, desc in available_tools():
            item = QListWidgetItem(f"{name} —— {desc[:36]}")
            item.setData(0x0100, name)          # Qt.UserRole
            item.setFlags(item.flags() | 0x00000010)  # Qt.ItemIsUserCheckable
            checked = enabled_tools is None or name in enabled_tools
            item.setCheckState(2 if checked else 0)   # Qt.Checked / Unchecked
            self.tool_list.addItem(item)
        tool_layout.addWidget(self.tool_list)
        root.addWidget(tool_group, 1)

        # ---- 按钮 ----
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._refresh_key_label()

    # ---------------- 内部 ----------------
    def _on_provider_changed(self, provider: str):
        preset = PROVIDER_PRESETS.get(provider)
        if preset:
            self.base_url_edit.setText(preset["base_url"])
            self.model_edit.setText(preset["model"])
        self._refresh_key_label()

    def _refresh_key_label(self):
        provider = self.provider_combo.currentText()
        preset = PROVIDER_PRESETS.get(provider, {})
        env = preset.get("api_key_env") or "LLM_API_KEY"
        if provider == "ollama":
            self.key_label.setText("本地服务，无需密钥")
            return
        has_key = bool(os.environ.get(env, "").strip())
        self.key_label.setText(
            f"{env}：{'已配置' if has_key else '未配置（请在系统环境变量中设置）'}"
        )

    # ---------------- 结果 ----------------
    def result_config(self) -> LLMConfig:
        return LLMConfig(
            provider=self.provider_combo.currentText(),
            base_url=self.base_url_edit.text().strip(),
            model=self.model_edit.text().strip(),
            api_key=self._config.api_key,
            temperature=float(self.temp_spin.value()),
            max_tokens=int(self.max_tokens_spin.value()),
            timeout=self._config.timeout,
            max_retries=self._config.max_retries,
        )

    def result_tools(self):
        """返回勾选的工具名集合；全部勾选时返回 None（表示不限制）。"""
        picked = []
        for i in range(self.tool_list.count()):
            item = self.tool_list.item(i)
            if item.checkState() == 2:
                picked.append(item.data(0x0100))
        return None if len(picked) == self.tool_list.count() else set(picked)


# ==========================================================================
# 后台工作线程
# ==========================================================================
class AgentWorker(QThread):
    """在后台线程里跑一次 agent 调用，避免阻塞界面。"""

    event_signal = pyqtSignal(str, dict)
    delta_signal = pyqtSignal(str)
    done_signal = pyqtSignal(str, str)   # (最终答案, 工具轨迹)
    error_signal = pyqtSignal(str)

    def __init__(self, question, ctx, retriever, config, history=None,
                 enabled_tools=None, parent=None, confirm=None, tracer=None):
        super().__init__(parent)
        self.question = question
        self.ctx = ctx
        self.retriever = retriever
        self.config = config
        self.history = history or []
        self.enabled_tools = enabled_tools
        self.confirm = confirm
        self.tracer = tracer

    def run(self):
        try:
            client = LLMClient(self.config)
            agent = ForecastAgent(
                client,
                self.ctx,
                retriever=self.retriever,
                on_event=lambda name, payload: self.event_signal.emit(name, payload),
                enabled_tools=self.enabled_tools,
                confirm=self.confirm,
                tracer=self.tracer,
            )
            result = agent.ask_stream(
                self.question,
                history=self.history,
                on_delta=lambda t: self.delta_signal.emit(t),
                should_stop=self.isInterruptionRequested,
            )
            self.done_signal.emit(result.answer, result.transcript())
        except Exception as e:
            self.error_signal.emit(f"{type(e).__name__}: {e}")
        finally:
            if self.tracer is not None:
                try:
                    self.tracer.close()
                except Exception:
                    pass


# ==========================================================================
# 主面板
# ==========================================================================
class AIAssistantDock(QDockWidget):
    """
    大模型分析助手面板。

    参数:
    results_provider : 无参可调用对象，返回 {变量名: ndarray(7,80,80)}
    regions_provider : 无参可调用对象，返回有效区域 id 列表
    record_dir       : 存放 EvaluationRecord.txt 等文件的目录（用于 RAG）
    """

    # 工作线程请求 UI 线程弹确认框
    confirm_request = pyqtSignal(str, dict)

    def __init__(self, parent, results_provider, regions_provider,
                 record_dir=None, title="AI 分析助手",
                 runner_provider=None, results_consumer=None):
        super().__init__(title, parent)
        self.results_provider = results_provider
        self.regions_provider = regions_provider
        # 模型运行器：AI 通过它真正驱动小模型；结果推送回界面用 results_consumer
        self.runner_provider = runner_provider
        self.results_consumer = results_consumer
        self.record_dir = record_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "PYQTUIv7"
        )
        self.config = LLMConfig.from_env()
        self.history = []
        self.retriever = None
        self._retriever_built = False
        self.worker = None
        self.enabled_tools = None       # None = 全部开放
        self._streamed_chars = 0
        self._started_at = None
        self._tool_calls = 0
        self.last_question = ""
        self.last_answer = ""
        self.last_transcript = ""
        # 跨线程确认用
        self._confirm_event = None
        self._confirm_box = {}
        self._last_trace = None
        self.tracer_enabled = True     # 每次运行落一条 JSONL trace

        self.setObjectName("aiAssistantDock")
        self._build_ui()
        self.confirm_request.connect(self._on_confirm_request)
        self._refresh_status()

    # ------------------------------------------------------------------
    def _build_ui(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self.status_label = QLabel("模型状态: 未初始化")
        self.status_label.setObjectName("aiStatus")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.transcript = QTextEdit()
        self.transcript.setObjectName("aiTranscript")
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText(
            "先在「模型预测」页执行一次全区域预测，再在这里提问，例如：\n"
            "未来一周渤海海温整体是升还是降？"
        )
        layout.addWidget(self.transcript, 1)

        quick_group = QGroupBox("快捷指令")
        quick_layout = QVBoxLayout(quick_group)
        row = QHBoxLayout()
        self.quick_combo = QComboBox()
        self.quick_combo.addItems([
            "未来一周各要素的整体变化趋势如何？",
            "哪些区域的温度异常偏高或偏低？",
            "这次预报的可信度怎么样？",
            "海温和叶绿素的空间分布是否相关？",
            "用三句话总结最值得关注的信号。",
        ])
        row.addWidget(self.quick_combo, 1)
        fill_btn = QPushButton("填入")
        fill_btn.setProperty("variant", "ghost")
        fill_btn.clicked.connect(lambda: self.input_edit.setText(self.quick_combo.currentText()))
        row.addWidget(fill_btn)
        quick_layout.addLayout(row)
        layout.addWidget(quick_group)

        # 执行许可（HITL）：默认不允许 AI 触发真实推理
        self.allow_predict_check = QCheckBox("允许 AI 触发模型推理（会真实占用计算资源，可勾选后免逐次确认）")
        self.allow_predict_check.setChecked(False)
        self.allow_predict_check.setToolTip(
            "不勾选时，AI 每次请求执行 predict_regions 都会弹窗向你确认"
        )
        layout.addWidget(self.allow_predict_check)

        # 输入行
        input_row = QHBoxLayout()
        self.input_edit = QLineEdit()
        self.input_edit.setObjectName("aiInput")
        self.input_edit.setPlaceholderText("输入问题后回车，或在下方点「提问」")
        self.input_edit.returnPressed.connect(self.send_question)
        input_row.addWidget(self.input_edit, 1)
        layout.addLayout(input_row)

        # 操作按钮
        btn_row = QHBoxLayout()
        self.send_btn = QPushButton("提问")
        self.send_btn.setProperty("variant", "primary")
        self.send_btn.clicked.connect(self.send_question)
        btn_row.addWidget(self.send_btn)

        self.explain_btn = QPushButton("一键解读")
        self.explain_btn.clicked.connect(self.explain_results)
        btn_row.addWidget(self.explain_btn)

        self.weekly_btn = QPushButton("生成周报")
        self.weekly_btn.clicked.connect(self.generate_weekly_report)
        btn_row.addWidget(self.weekly_btn)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setProperty("variant", "danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_generation)
        btn_row.addWidget(self.stop_btn)
        layout.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        self.settings_btn = QPushButton("设置")
        self.settings_btn.setProperty("variant", "ghost")
        self.settings_btn.clicked.connect(self.open_settings)
        btn_row2.addWidget(self.settings_btn)

        self.export_btn = QPushButton("导出报告")
        self.export_btn.setProperty("variant", "ghost")
        self.export_btn.clicked.connect(self.export_report)
        btn_row2.addWidget(self.export_btn)

        self.save_btn = QPushButton("保存会话")
        self.save_btn.setProperty("variant", "ghost")
        self.save_btn.clicked.connect(self.save_session)
        btn_row2.addWidget(self.save_btn)

        self.load_btn = QPushButton("加载会话")
        self.load_btn.setProperty("variant", "ghost")
        self.load_btn.clicked.connect(self.load_session)
        btn_row2.addWidget(self.load_btn)
        layout.addLayout(btn_row2)

        self.stats_label = QLabel("")
        self.stats_label.setProperty("role", "hint")
        layout.addWidget(self.stats_label)

        self.setWidget(container)

    # ------------------------------------------------------------------
    def _refresh_status(self):
        if self.config.is_configured():
            tools = "全部" if self.enabled_tools is None else f"{len(self.enabled_tools)} 个"
            self.status_label.setText(
                f"模型: {self.config.provider} / {self.config.model}　"
                f"温度 {self.config.temperature:.1f}　工具 {tools}"
            )
        else:
            self.status_label.setText(
                "未配置密钥 —— 设置环境变量 DEEPSEEK_API_KEY 后重启即可启用"
            )

    def _ensure_retriever(self):
        if not self._retriever_built:
            self._retriever_built = True
            try:
                self.retriever = build_default_index(self.record_dir)
            except Exception:
                self.retriever = None

    def _current_context(self):
        try:
            results = self.results_provider() or {}
        except Exception:
            results = {}
        try:
            regions = list(self.regions_provider() or [])
        except Exception:
            regions = []
        if not results and self.runner_provider is None:
            # 既没有预报结果、也没有模型运行器，才认为无法分析
            return None
        return ForecastContext(
            results,
            regions=regions or None,
            runner=self._get_runner(),
            on_results=self._push_results,
        )

    def _get_runner(self):
        """惰性获取模型运行器（首次调用时才构造，避免拖慢面板启动）。"""
        if self.runner_provider is None:
            return None
        try:
            return self.runner_provider()
        except Exception as e:  # noqa: BLE001
            self._append("error", f"模型运行器不可用：{e}")
            return None

    # ------------------------------------------------------------------
    # 人工确认（HITL）：工作线程 → UI 线程 → 回传结果
    # ------------------------------------------------------------------
    def _confirm_from_worker(self, name: str, args: dict) -> bool:
        """
        由工作线程调用。危险操作会同步等待 UI 线程弹出确认框。
        返回 False 时工具不会执行。
        """
        if name != "predict_regions":
            return True
        if self.allow_predict_check.isChecked():
            return True

        ev = threading.Event()
        self._confirm_event = ev
        self._confirm_box = {}
        self.confirm_request.emit(name, dict(args or {}))
        if not ev.wait(timeout=120):
            return False
        return bool(self._confirm_box.get("ok"))

    def _on_confirm_request(self, name: str, args: dict):
        """在 UI 线程弹确认框，并把结果回传给等待中的工作线程。"""
        ev = self._confirm_event
        detail = ", ".join(f"{k}={v}" for k, v in args.items()) or "（无参数）"
        ret = QMessageBox.question(
            self,
            "确认执行",
            f"AI 请求执行高成本操作：\n\n工具：{name}\n参数：{detail}\n\n"
            f"该操作会真实加载模型并推理，可能耗时数十秒。是否允许？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        self._confirm_box = {"ok": ret == QMessageBox.Yes}
        if ev is not None:
            ev.set()

    def _push_results(self, results):
        """AI 触发推理后，把新结果写回界面并重绘。"""
        if not results:
            return
        try:
            if self.results_consumer is not None:
                self.results_consumer(results)
                self._append("tool", f"推理结果已回填界面（{len(results)} 个变量），画布已刷新")
        except Exception as e:  # noqa: BLE001
            self._append("error", f"回填界面失败：{e}")

    # ------------------------------------------------------------------
    def _append(self, role: str, text: str) -> None:
        colors = {"user": "#7dd3fc", "assistant": "#5eead4", "tool": "#fbbf24", "error": "#f87171"}
        color = colors.get(role, "#e6f3fa")
        escaped = html.escape(text).replace("\n", "<br>")
        self.transcript.append(f'<b style="color:{color}">[{role}]</b> {escaped}')

    def _guard(self, ctx) -> bool:
        if not self.config.is_configured():
            self._append("error", f"未检测到密钥。\n{self.config.explain_missing_key()}")
            return False
        if ctx is None:
            self._append("error", "当前没有可分析的预报结果，也没有绑定模型运行器。")
            return False
        # 没有结果但能跑模型时允许继续（让 AI 现场触发推理）
        if not ctx.variables and ctx.runner is None:
            self._append("error", "当前没有预报结果，也没有可用的模型运行器。请先到「模型预测」页执行一次预测。")
            return False
        if self.worker is not None and self.worker.isRunning():
            self._append("error", "上一个分析任务还在进行，请稍候或点「停止」。")
            return False
        return True

    def _start(self, question: str) -> None:
        ctx = self._current_context()
        if not self._guard(ctx):
            return

        self._ensure_retriever()
        self._append("user", question)
        self.last_question = question
        self._streamed_chars = 0
        self._tool_calls = 0
        self._started_at = datetime.datetime.now()
        self.transcript.append('<b style="color:#5eead4">[assistant]</b> ')

        self._set_busy(True)
        tracer = Tracer(run_name="chat") if self.tracer_enabled else None
        self._last_trace = tracer.path if tracer is not None else None
        self.worker = AgentWorker(
            question, ctx, self.retriever, self.config,
            history=list(self.history), enabled_tools=self.enabled_tools,
            parent=self, confirm=self._confirm_from_worker, tracer=tracer,
        )
        self.worker.event_signal.connect(self._on_event)
        self.worker.delta_signal.connect(self._on_delta)
        self.worker.done_signal.connect(self._on_done)
        self.worker.error_signal.connect(self._on_error)
        self.worker.start()

    def _set_busy(self, busy: bool):
        self.send_btn.setEnabled(not busy)
        self.explain_btn.setEnabled(not busy)
        self.weekly_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)

    # ------------------------------------------------------------------
    def send_question(self):
        question = self.input_edit.text().strip()
        if not question:
            return
        self.input_edit.clear()
        self._start(question)

    def explain_results(self):
        ctx = self._current_context()
        if not self._guard(ctx):
            return
        self._start(build_explain_prompt(ctx))

    def stop_generation(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self._append("error", "已请求停止，将在当前轮次结束时中断。")

    # ------------------------------------------------------------------
    def _on_event(self, name: str, payload: dict):
        if name == "tool_call":
            self._tool_calls += 1
            args = json.dumps(payload.get("arguments", {}), ensure_ascii=False)
            self._append("tool", f"调用 {payload.get('name')} 参数 {args}")
        elif name == "tool_result":
            data = json.dumps(payload.get("result", {}), ensure_ascii=False)
            if len(data) > 180:
                data = data[:180] + " ..."
            self._append("tool", f"{payload.get('name')} → {data}")

    def _on_delta(self, text: str):
        if not text:
            return
        self._streamed_chars += len(text)
        cursor = self.transcript.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text)
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()

    def _on_done(self, answer: str, transcript: str):
        if self._streamed_chars == 0:
            self._append("assistant", answer)
        else:
            self.transcript.append("")
        self.last_answer = answer
        self.last_transcript = transcript
        self.history.append({"role": "user", "content": "（上一轮已通过工具完成分析）"})
        self.history.append({"role": "assistant", "content": answer})
        self.history = self.history[-8:]
        self._finish_stats()
        self._set_busy(False)
        self._finalize_weekly_report(answer)

    def _finalize_weekly_report(self, answer: str):
        """若当前请求是周报生成，把模型解读补写进已落盘的骨架文件。"""
        pending = getattr(self, "_pending_report", None)
        if not pending:
            return
        fname, header = pending
        self._pending_report = None
        try:
            with open(fname, "w", encoding="utf-8") as f:
                f.write(header + "\n" + answer + "\n")
            self._append("assistant", f"周报已完成：{fname}")
        except OSError as e:
            self._append("error", f"写入周报失败：{e}")

    def _on_error(self, message: str):
        self._append("error", f"分析失败: {message}")
        self._finish_stats()
        self._set_busy(False)

    def _finish_stats(self):
        if self._started_at is None:
            return
        cost = (datetime.datetime.now() - self._started_at).total_seconds()
        trace = f" · trace: {os.path.basename(self._last_trace)}" if self._last_trace else ""
        self.stats_label.setText(
            f"上次请求：耗时 {cost:.1f}s · 工具调用 {self._tool_calls} 次 · "
            f"输出 {self._streamed_chars} 字符{trace}"
        )
        self._started_at = None

    # ------------------------------------------------------------------
    # 设置
    # ------------------------------------------------------------------
    def open_settings(self):
        dlg = LLMSettingsDialog(self.config, self.enabled_tools, self)
        if dlg.exec_() == QDialog.Accepted:
            self.config = dlg.result_config()
            self.enabled_tools = dlg.result_tools()
            self._refresh_status()
            self._append("assistant", f"设置已更新：{self.config.describe()}")

    # ------------------------------------------------------------------
    # 周报生成
    # ------------------------------------------------------------------
    def generate_weekly_report(self):
        """生成结构化周报：先本地汇总，再让模型补充解读，最后落盘。"""
        ctx = self._current_context()
        if not self._guard(ctx):
            return

        from .tools import ToolRegistry
        reg = ToolRegistry(ctx, enabled=["forecast_summary", "find_anomalies", "basin_series"])

        summary = reg.call("forecast_summary", {})
        anomalies = {}
        for var in ctx.variables:
            res = reg.call("find_anomalies", {"variable": var, "day": 6, "threshold": 2.0})
            if res.get("anomalies"):
                anomalies[var] = res["anomalies"]

        lines = ["# 渤海海洋环境预报周报", ""]
        lines.append(f"生成时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"预报变量：{'、'.join(ctx.variables)}")
        lines.append(f"参与区域：{len(ctx.regions)} 个")
        lines.append("")
        lines.append("## 一、各要素总体情况（第 1 天 → 第 7 天）")
        lines.append("")
        lines.append("| 要素 | 起始均值 | 结束均值 | 变化 | 单位 |")
        lines.append("|---|---|---|---|---|")
        for s in summary.get("summaries", []):
            lines.append(f"| {s['variable']} | {s['day1_mean']} | {s['day7_mean']} | "
                         f"{s['change']:+.3f} | {s['unit']} |")
        lines.append("")
        lines.append("## 二、第 7 天异常区域（稳健 z 分数 ≥ 2）")
        lines.append("")
        if anomalies:
            for var, items in anomalies.items():
                top = "、".join(f"{a['region']}({a['direction']} {a['z_score']:+.1f})"
                                for a in items[:5])
                lines.append(f"- **{var}**：{top}")
        else:
            lines.append("- 未检出显著异常区域")
        lines.append("")
        lines.append("## 三、模型解读")
        lines.append("")

        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "runs", "reports")
        os.makedirs(path, exist_ok=True)
        fname = os.path.join(path, f"weekly_{datetime.datetime.now():%Y%m%d_%H%M%S}.md")

        header = "\n".join(lines)
        # 先落盘本地汇总，保证即使模型不可用也有产出
        try:
            with open(fname, "w", encoding="utf-8") as f:
                f.write(header + "（模型解读生成中……）\n")
        except OSError as e:
            self._append("error", f"写入周报失败：{e}")
            return

        self._append("assistant", f"周报骨架已生成：{fname}\n正在请模型补充解读……")

        # 让模型基于同一份上下文补一段解读
        question = (
            "请基于预报结果写一段 150 字以内的周报解读，包含：总体趋势、"
            "需要关注的区域、以及结论的可信度提醒。不要罗列全部数字。"
        )
        self._pending_report = (fname, header)
        self._start(question)

    # ------------------------------------------------------------------
    # 导出 / 会话
    # ------------------------------------------------------------------
    def _reports_dir(self):
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "runs", "reports")
        os.makedirs(d, exist_ok=True)
        return d

    def export_report(self):
        if not self.last_answer:
            self._append("error", "还没有可导出的分析结果，请先提问或点「一键解读」。")
            return

        ctx = self._current_context()
        variables = "、".join(ctx.variables) if ctx else "（无）"
        regions = len(ctx.regions) if ctx else 0
        path = os.path.join(self._reports_dir(),
                            f"ai_report_{datetime.datetime.now():%Y%m%d_%H%M%S}.md")

        lines = [
            "# 渤海海洋预报 · AI 分析报告",
            "",
            f"- 生成时间：{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
            f"- 模型：{self.config.provider} / {self.config.model}",
            f"- 预报变量：{variables}",
            f"- 参与区域：{regions} 个",
            "",
            "## 问题",
            "",
            self.last_question or "（一键解读）",
            "",
            "## 分析结论",
            "",
            self.last_answer,
            "",
            "## 工具调用轨迹",
            "",
            "```",
            self.last_transcript or "（未调用工具）",
            "```",
            "",
            "> 结论基于当前加载的预报结果自动生成；若 SST 来自备份目录，",
            "> 时相可能与其它变量不一致，结果仅供链路验证。",
        ]
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            self._append("assistant", f"报告已导出：{path}")
        except OSError as e:
            self._append("error", f"导出失败：{e}")

    def save_session(self):
        """把对话历史保存为 JSON，便于下次继续。"""
        if not self.history:
            self._append("error", "当前没有可保存的对话历史。")
            return
        path = os.path.join(self._reports_dir(),
                            f"session_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")
        payload = {
            "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "model": f"{self.config.provider}/{self.config.model}",
            "history": self.history,
            "last_question": self.last_question,
            "last_answer": self.last_answer,
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            self._append("assistant", f"会话已保存：{path}")
        except OSError as e:
            self._append("error", f"保存失败：{e}")

    def load_session(self):
        """加载最近一次保存的会话。"""
        d = self._reports_dir()
        files = sorted(
            (f for f in os.listdir(d) if f.startswith("session_") and f.endswith(".json")),
            reverse=True,
        )
        if not files:
            self._append("error", "没有找到已保存的会话。")
            return
        path = os.path.join(d, files[0])
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            self._append("error", f"读取失败：{e}")
            return
        self.history = payload.get("history", [])[-8:]
        self.last_question = payload.get("last_question", "")
        self.last_answer = payload.get("last_answer", "")
        self._append("assistant",
                     f"已加载会话：{files[0]}（{len(self.history)} 条上下文）")
        if self.last_answer:
            self._append("assistant", f"上次结论：{self.last_answer[:300]}")

    def clear_transcript(self):
        self.transcript.clear()
        self.history.clear()
        self.last_answer = ""
        self.last_transcript = ""
        self.stats_label.setText("")
