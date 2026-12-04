"""
启动闪屏（从 v2.0 移植并适配统一主题）

特性：
  * 深海渐变背景 + 三层正弦波浪动画
  * 顶部标题 / 副标题
  * 中部轮播：默认 4 张 Emoji 卡片；把同名图片放到本文件同级目录会自动替换为图片
  * 底部进度条 + 百分比 + 动态省略号
  * 状态提示可随初始化步骤更新

用法：
    splash = AnimatedSplashScreen()
    splash.set_progress(10, "正在创建主窗口...")
    ...
    splash.finish(main_window)
"""

from __future__ import annotations

import math
import os

from PyQt5.QtCore import QRect, QSize, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import QApplication, QSplashScreen

APP_TITLE = "海洋数据监测预报系统"
APP_SUBTITLE = "Multi-variable Spatiotemporal Ocean Intelligence System"
APP_VERSION = "v2.1"
APP_CREDIT = "YangRui-HEU © 2026"


class AnimatedSplashScreen(QSplashScreen):
    """带动画效果和后台初始化的启动闪屏。"""

    # 轮播项：(图标或图片文件名, 标题, 描述)
    CAROUSEL = [
        ("🌊", "海洋数据监测预报系统", "基于 Copernicus Marine 数据服务"),
        ("🗺️", "多源数据融合", "卫星遥感 · 现场观测 · 数值模型"),
        ("🤖", "AI 智能分析", "大模型工具调用 · 检索增强 · 多轮推理"),
        ("📊", "多维可视化", "空间分布 · 时间序列 · 七天预报"),
    ]

    def __init__(self):
        self.size = QSize(1100, 700)
        pix = QPixmap(self.size)
        pix.fill(Qt.transparent)
        super().__init__(pix)
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, False)

        # 准备轮播项：同级目录若存在同名图片则用图片
        self._slides = []
        script_dir = os.path.dirname(os.path.abspath(__file__))
        for icon, title, desc in self.CAROUSEL:
            img_path = os.path.join(script_dir, icon)
            if icon.lower().endswith((".png", ".jpg", ".jpeg")) and os.path.isfile(img_path):
                pixmap = QPixmap(img_path)
                if not pixmap.isNull():
                    self._slides.append(("image", pixmap, title, desc))
                    continue
            self._slides.append(("emoji", icon, title, desc))

        self._wave_offset = 0.0
        self._carousel_idx = 0
        self._progress = 0
        self._message = "正在初始化..."
        self._dots = 0

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start(50)

        self._carousel_timer = QTimer(self)
        self._carousel_timer.timeout.connect(self._next_carousel)
        self._carousel_timer.start(3500)

        self.show()

    # ------------------------------------------------------------------
    def set_progress(self, value: int, message: str = ""):
        """更新进度（0-100）与提示文字，并立即重绘。"""
        self._progress = min(max(int(value), 0), 100)
        if message:
            self._message = message
        QApplication.processEvents()

    def finish(self, window):
        """关闭闪屏前停掉定时器，避免持有已销毁对象。"""
        self._anim_timer.stop()
        self._carousel_timer.stop()
        super().finish(window)

    # ------------------------------------------------------------------
    def _tick(self):
        self._wave_offset = (self._wave_offset + 0.08) % (2 * math.pi)
        self._dots = (self._dots + 1) % 20
        self.repaint()

    def _next_carousel(self):
        if self._slides:
            self._carousel_idx = (self._carousel_idx + 1) % len(self._slides)

    # ------------------------------------------------------------------
    def paintEvent(self, event):
        painter = QPainter(self)
        if not painter.isActive():
            return
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.size.width(), self.size.height()

        # 背景渐变
        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor(7, 26, 40))
        grad.setColorAt(0.5, QColor(13, 43, 62))
        grad.setColorAt(1.0, QColor(4, 16, 28))
        painter.fillRect(self.rect(), grad)

        # 三层正弦波浪
        for layer, (amp, freq, color, alpha) in enumerate([
            (25, 0.012, QColor(30, 144, 200), 40),
            (35, 0.016, QColor(50, 180, 230), 30),
            (18, 0.010, QColor(100, 210, 255), 20),
        ]):
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), alpha), 2))
            path = QPainterPath()
            base_y = h - 110 + layer * 28
            path.moveTo(0, base_y)
            for x in range(0, w + 2, 4):
                y = base_y + amp * math.sin(x * freq + self._wave_offset + layer * 1.5)
                path.lineTo(x, y)
            path.lineTo(w, h)
            path.lineTo(0, h)
            path.closeSubpath()
            painter.fillPath(path, QColor(color.red(), color.green(), color.blue(), alpha // 2))

        # 顶部 / 底部装饰线
        grad2 = QLinearGradient(0, 0, w, 0)
        grad2.setColorAt(0.0, QColor(56, 189, 248, 0))
        grad2.setColorAt(0.5, QColor(56, 189, 248, 140))
        grad2.setColorAt(1.0, QColor(56, 189, 248, 0))
        painter.fillRect(0, 0, w, 3, grad2)

        # 标题与副标题
        painter.setFont(QFont("Microsoft YaHei UI", 30, QFont.Bold))
        painter.setPen(QColor(230, 243, 250))
        painter.drawText(QRect(0, 55, w, 55), Qt.AlignCenter, APP_TITLE)

        painter.setFont(QFont("Microsoft YaHei UI", 13))
        painter.setPen(QColor(150, 200, 230))
        painter.drawText(QRect(0, 112, w, 28), Qt.AlignCenter, APP_SUBTITLE)

        # 中部轮播
        if self._slides:
            slide = self._slides[self._carousel_idx]
            if slide[0] == "image":
                _, pixmap, title, desc = slide
                display_w = min(pixmap.width(), 420)
                scaled = pixmap.scaled(display_w, 260, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                painter.drawPixmap((w - scaled.width()) // 2, 170, scaled)
                painter.setFont(QFont("Microsoft YaHei UI", 20, QFont.Bold))
                painter.setPen(QColor(200, 230, 255))
                painter.drawText(QRect(60, 445, w - 120, 38), Qt.AlignCenter, title)
                painter.setFont(QFont("Microsoft YaHei UI", 14))
                painter.setPen(QColor(160, 200, 230))
                painter.drawText(QRect(60, 485, w - 120, 30), Qt.AlignCenter, desc)
            else:
                _, icon, title, desc = slide
                painter.setFont(QFont("Segoe UI Emoji", 54))
                painter.setPen(QColor(100, 210, 255))
                painter.drawText(QRect(0, 180, w, 80), Qt.AlignCenter, icon)

                painter.setFont(QFont("Microsoft YaHei UI", 20, QFont.Bold))
                painter.setPen(QColor(200, 230, 255))
                painter.drawText(QRect(60, 275, w - 120, 40), Qt.AlignCenter, title)

                painter.setFont(QFont("Microsoft YaHei UI", 14))
                painter.setPen(QColor(160, 200, 230))
                painter.drawText(QRect(60, 318, w - 120, 30), Qt.AlignCenter, desc)

            # 轮播指示点
            n = len(self._slides)
            dot_total = n * 14
            start_x = (w - dot_total) // 2
            for i in range(n):
                c = QColor(56, 189, 248) if i == self._carousel_idx else QColor(60, 100, 130)
                painter.setBrush(c)
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(start_x + i * 14 + 4, 360, 6, 6)

        # 进度条
        bar_x, bar_y, bar_w, bar_h = 140, h - 175, w - 280, 10
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(30, 80, 130, 110))
        painter.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 5, 5)

        grad3 = QLinearGradient(bar_x, 0, bar_x + bar_w, 0)
        grad3.setColorAt(0.0, QColor(14, 165, 233))
        grad3.setColorAt(0.5, QColor(56, 189, 248))
        grad3.setColorAt(1.0, QColor(52, 211, 153))
        painter.setBrush(grad3)
        fill_w = int(bar_w * self._progress / 100)
        if fill_w > 0:
            painter.drawRoundedRect(bar_x, bar_y, fill_w, bar_h, 5, 5)

        # 进度文字
        painter.setFont(QFont("Microsoft YaHei UI", 13))
        painter.setPen(QColor(180, 210, 235))
        dots = "." * (self._dots // 5 % 4)
        painter.drawText(QRect(0, bar_y + 22, w, 30), Qt.AlignCenter,
                         f"{self._message}{dots}")

        painter.setFont(QFont("Microsoft YaHei UI", 12))
        painter.setPen(QColor(110, 170, 210))
        painter.drawText(QRect(0, bar_y + 54, w, 24), Qt.AlignCenter, f"{self._progress}%")

        # 页脚
        painter.setFont(QFont("Microsoft YaHei UI", 11))
        painter.setPen(QColor(80, 130, 170))
        painter.drawText(QRect(30, h - 42, w - 60, 24), Qt.AlignLeft, APP_CREDIT)
        painter.drawText(QRect(30, h - 42, w - 60, 24), Qt.AlignRight, APP_VERSION)

        painter.end()
