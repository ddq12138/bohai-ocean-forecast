"""
大模型接入层 —— PyQt 聊天面板

以 QDockWidget 形式挂在主窗口右侧，提供：
  * 多轮对话（保留上下文）
  * 「一键解读」按钮：让模型自行调用工具分析当前预报结果
  * 工具调用的实时展示（调用了哪个工具、参数、返回摘要）
  * 大模型不可用时的友好降级提示

面板不直接依赖 torch：预报结果通过两个回调从主窗口取，
因此即使没装 PyTorch 也能打开这个面板（只是会提示没有可分析的结果）。
"""

from __future__ import annotations

import html
import json
import os

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDockWidget,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .agent import ForecastAgent
from .client import LLMClient
from .config import LLMConfig
from .prompts import build_explain_prompt
from .rag import build_default_index
from .tools import ForecastContext


class AgentWorker(QThread):
    """在后台线程里跑一次 agent 调用，避免阻塞界面。"""

    event_signal = pyqtSignal(str, dict)
    done_signal = pyqtSignal(str, str)   # (最终答案, 工具调用轨迹)
    error_signal = pyqtSignal(str)

    def __init__(self, question, ctx, retriever, config, history=None, parent=None):
        super().__init__(parent)
        self.question = question
        self.ctx = ctx
        self.retriever = retriever
        self.config = config
        self.history = history or []

    def run(self):
        try:
            client = LLMClient(self.config)
            agent = ForecastAgent(
                client,
                self.ctx,
                retriever=self.retriever,
                on_event=lambda name, payload: self.event_signal.emit(name, payload),
            )
            result = agent.ask(self.question, history=self.history)
            self.done_signal.emit(result.answer, result.transcript())
        except Exception as e:  # 网络/鉴权/解析异常统一回传界面
            self.error_signal.emit(f"{type(e).__name__}: {e}")


class AIAssistantDock(QDockWidget):
    """
    大模型分析助手面板。

    参数:
    results_provider : 无参可调用对象，返回 {变量名: ndarray(7,80,80)}
    regions_provider : 无参可调用对象，返回有效区域 id 列表
    record_dir       : 存放 EvaluationRecord.txt 等文件的目录（用于 RAG）
    """

    def __init__(self, parent, results_provider, regions_provider,
                 record_dir=None, title="AI 分析助手"):
        super().__init__(title, parent)
        self.results_provider = results_provider
        self.regions_provider = regions_provider
        self.record_dir = record_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "PYQTUIv7"
        )
        self.config = LLMConfig.from_env()
        self.history = []
        self.retriever = None
        self._retriever_built = False
        self.worker = None

        self.setObjectName("aiAssistantDock")
        self.setAllowedAreas(self.allowedAreas())
        self._build_ui()
        self._refresh_status()

    # ------------------------------------------------------------------
    def _build_ui(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # 状态行
        self.status_label = QLabel("模型状态: 未初始化")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        # 对话记录
        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText(
            "先在上方「模型预测」页点击「执行全区域预测」，"
            "然后在这里提问，例如：未来一周渤海海温整体是升还是降？"
        )
        layout.addWidget(self.transcript, 1)

        # 快捷问题
        quick_group = QGroupBox("快捷提问")
        quick_layout = QVBoxLayout(quick_group)
        row = QHBoxLayout()
        self.quick_combo = QComboBox()
        self.quick_combo.addItems([
            "未来一周各要素的整体变化趋势如何？",
            "哪些区域的变化最剧烈？",
            "这次预报的可信度怎么样？",
            "海温和叶绿素的变化是否相关？",
        ])
        row.addWidget(self.quick_combo, 1)
        quick_btn = QPushButton("填入")
        quick_btn.clicked.connect(
            lambda: self.input_edit.setText(self.quick_combo.currentText())
        )
        row.addWidget(quick_btn)
        quick_layout.addLayout(row)
        layout.addWidget(quick_group)

        # 输入行
        input_row = QHBoxLayout()
        self.input_edit = QLineEdit()
        self.input_edit.setPlaceholderText("输入问题后回车或点击「提问」")
        self.input_edit.returnPressed.connect(self.send_question)
        input_row.addWidget(self.input_edit, 1)

        self.send_btn = QPushButton("提问")
        self.send_btn.clicked.connect(self.send_question)
        input_row.addWidget(self.send_btn)

        self.explain_btn = QPushButton("一键解读")
        self.explain_btn.clicked.connect(self.explain_results)
        input_row.addWidget(self.explain_btn)

        self.clear_btn = QPushButton("清空")
        self.clear_btn.clicked.connect(self.clear_transcript)
        input_row.addWidget(self.clear_btn)

        layout.addLayout(input_row)
        self.setWidget(container)

    # ------------------------------------------------------------------
    def _refresh_status(self):
        if self.config.is_configured():
            self.status_label.setText(f"模型状态: 就绪（{self.config.describe()}）")
        else:
            self.status_label.setText(
                "模型状态: 未配置密钥 —— 设置环境变量 DEEPSEEK_API_KEY 后重启即可启用"
            )

    def _ensure_retriever(self):
        if not self._retriever_built:
            self._retriever_built = True
            try:
                self.retriever = build_default_index(self.record_dir)
            except Exception:
                self.retriever = None

    # ------------------------------------------------------------------
    def _current_context(self):
        """从主窗口取当前预报结果，组装成 ForecastContext。"""
        try:
            results = self.results_provider() or {}
        except Exception:
            results = {}
        regions = []
        try:
            regions = list(self.regions_provider() or [])
        except Exception:
            regions = []
        if not results:
            return None
        return ForecastContext(results, regions=regions or None)

    def _append(self, role: str, text: str) -> None:
        colors = {"user": "#1a5fb4", "assistant": "#26a269", "tool": "#986a44", "error": "#c01c28"}
        color = colors.get(role, "#333333")
        escaped = html.escape(text).replace("\n", "<br>")
        self.transcript.append(f'<b style="color:{color}">[{role}]</b> {escaped}')

    # ------------------------------------------------------------------
    def _guard(self, ctx) -> bool:
        """统一的前置检查：密钥、是否已有预报结果、是否已有任务在跑。"""
        if not self.config.is_configured():
            self._append("error", self.config.explain_missing_key())
            return False
        if ctx is None or not ctx.variables:
            self._append(
                "error",
                "当前没有可分析的预报结果。请先到「模型预测」页执行一次全区域预测。",
            )
            return False
        if self.worker is not None and self.worker.isRunning():
            self._append("error", "上一个分析任务还在进行，请稍候。")
            return False
        return True

    def _start(self, question: str) -> None:
        ctx = self._current_context()
        if not self._guard(ctx):
            return

        self._ensure_retriever()
        self._append("user", question)
        self.send_btn.setEnabled(False)
        self.explain_btn.setEnabled(False)

        self.worker = AgentWorker(
            question, ctx, self.retriever, self.config, history=list(self.history), parent=self
        )
        self.worker.event_signal.connect(self._on_event)
        self.worker.done_signal.connect(self._on_done)
        self.worker.error_signal.connect(self._on_error)
        self.worker.start()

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

    # ------------------------------------------------------------------
    def _on_event(self, name: str, payload: dict):
        if name == "tool_call":
            args = json.dumps(payload.get("arguments", {}), ensure_ascii=False)
            self._append("tool", f"调用工具 {payload.get('name')} 参数 {args}")
        elif name == "tool_result":
            data = json.dumps(payload.get("result", {}), ensure_ascii=False)
            if len(data) > 200:
                data = data[:200] + " ..."
            self._append("tool", f"{payload.get('name')} 返回 {data}")

    def _on_done(self, answer: str, transcript: str):
        self._append("assistant", answer)
        if transcript and transcript != "（未调用工具）":
            self.history.append({"role": "user", "content": "（上一轮已通过工具完成分析）"})
            self.history.append({"role": "assistant", "content": answer})
            self.history = self.history[-8:]  # 只保留最近几轮，控制 prompt 长度
        self._restore_buttons()

    def _on_error(self, message: str):
        self._append("error", f"分析失败: {message}")
        self._restore_buttons()

    def _restore_buttons(self):
        self.send_btn.setEnabled(True)
        self.explain_btn.setEnabled(True)

    def clear_transcript(self):
        self.transcript.clear()
        self.history.clear()
