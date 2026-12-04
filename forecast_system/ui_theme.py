"""
UI 主题（Ocean Dark）

从 Main_test.py 里 250 行的内联样式表中抽出，独立维护。

为什么单独放一个文件
-------------------
1. 原样式表内联在 4000+ 行的主窗口里，改一个颜色要翻很久；
2. 原样式表用了 CSS 的 repeating-linear-gradient，Qt 不支持，导致
   **整份样式表被静默丢弃**（界面退回白灰）；
3. 原样式只覆盖了 35 个选择器，QSlider / QCheckBox / QScrollBar / QMenu /
   QDockWidget / 表格隔行等都没样式，整体观感不统一。

设计约定
--------
- 颜色：深海蓝底 + 青蓝高亮，正文用高对比浅色
- 圆角统一 6px，内边距 6–12px
- 所有可交互控件都有 hover / pressed / disabled 三态
- 只用 Qt 支持的渐变函数（qlineargradient），绝不用 CSS repeating-*
"""

# ---------------- 设计变量（改这里即可整体换肤） ----------------
BG_DEEP = "#071a28"      # 最底层
BG_PANEL = "#0d2b3e"     # 面板
BG_RAISED = "#123a52"    # 抬升块（输入框、tab 未选中）
BG_HOVER = "#17506e"     # 悬停
BORDER = "#1d5473"       # 描边
BORDER_LIGHT = "#2a6f92"
TEXT = "#e6f3fa"         # 正文
TEXT_MUTED = "#9fc3d6"   # 次要文字
ACCENT = "#38bdf8"       # 主高亮
ACCENT_DARK = "#0ea5e9"
SUCCESS = "#34d399"
WARN = "#fbbf24"
DANGER = "#f87171"

OCEAN_QSS = f"""
/* ============================================================
   全局
   ============================================================ */
QWidget {{
    color: {TEXT};
    font-family: "Microsoft YaHei UI", "Segoe UI", "Arial";
    font-size: 12px;
}}

QMainWindow {{
    background: qlineargradient(
        x1:0, y1:0, x2:0, y2:1,
        stop:0 #0b3149,
        stop:0.45 {BG_PANEL},
        stop:1 {BG_DEEP}
    );
}}

QDialog {{
    background-color: {BG_PANEL};
}}

/* ============================================================
   选项卡
   ============================================================ */
QTabWidget::pane {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
    top: -1px;
}}

QTabBar::tab {{
    background: {BG_RAISED};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 18px;
    margin-right: 2px;
}}

QTabBar::tab:hover {{
    background: {BG_HOVER};
    color: {TEXT};
}}

QTabBar::tab:selected {{
    background: {ACCENT_DARK};
    color: #04222f;
    font-weight: bold;
    border-color: {ACCENT};
}}

/* ============================================================
   分组框
   ============================================================ */
QGroupBox {{
    background: rgba(18, 58, 82, 0.55);
    border: 1px solid {BORDER};
    border-radius: 6px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
    font-weight: bold;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 2px 8px;
    color: {ACCENT};
    background: {BG_PANEL};
    border-radius: 4px;
}}

/* ============================================================
   按钮
   ============================================================ */
QPushButton {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                stop:0 {BG_HOVER}, stop:1 {BG_RAISED});
    color: {TEXT};
    border: 1px solid {BORDER_LIGHT};
    border-radius: 6px;
    padding: 6px 16px;
    min-height: 18px;
}}

QPushButton:hover {{
    background: {ACCENT_DARK};
    color: #04222f;
    border-color: {ACCENT};
}}

QPushButton:pressed {{
    background: #0b7fb0;
    color: #ffffff;
}}

QPushButton:disabled {{
    background: #0f2a3a;
    color: #5b7c8d;
    border-color: #17415a;
}}

QPushButton:default {{
    border: 1px solid {ACCENT};
}}

/* 主按钮（给按钮设 setProperty("variant", "primary") 即可） */
QPushButton[variant="primary"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                stop:0 {ACCENT}, stop:1 {ACCENT_DARK});
    color: #04222f;
    font-weight: bold;
    border: none;
}}
QPushButton[variant="primary"]:hover {{
    background: #7dd3fc;
}}
QPushButton[variant="danger"] {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                stop:0 #fb7185, stop:1 #e11d48);
    color: #ffffff;
    border: none;
    font-weight: bold;
}}
QPushButton[variant="danger"]:hover {{
    background: #fecdd3;
    color: #7f1d1d;
}}
QPushButton[variant="ghost"] {{
    background: transparent;
    border: 1px solid {BORDER_LIGHT};
    color: {TEXT_MUTED};
}}

/* ============================================================
   输入类
   ============================================================ */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateEdit {{
    background: {BG_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 5px 8px;
    min-height: 18px;
    selection-background-color: {ACCENT_DARK};
    selection-color: #04222f;
}}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus,
QDoubleSpinBox:focus, QDateEdit:focus {{
    border: 1px solid {ACCENT};
}}

QLineEdit:disabled, QComboBox:disabled {{
    color: #5b7c8d;
    background: #0f2a3a;
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}

QComboBox::down-arrow {{
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 6px solid {ACCENT};
    margin-right: 6px;
}}

QComboBox QAbstractItemView {{
    background: {BG_PANEL};
    color: {TEXT};
    border: 1px solid {BORDER_LIGHT};
    border-radius: 4px;
    selection-background-color: {ACCENT_DARK};
    selection-color: #04222f;
    outline: none;
}}

/* 日期/数值调节箭头 */
QSpinBox::up-button, QDoubleSpinBox::up-button,
QDateEdit::up-button {{
    background: {BG_HOVER};
    border: none;
    border-top-right-radius: 5px;
    width: 16px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button,
QDateEdit::down-button {{
    background: {BG_HOVER};
    border: none;
    border-bottom-right-radius: 5px;
    width: 16px;
}}

/* ============================================================
   文本区
   ============================================================ */
QTextEdit, QTextBrowser, QPlainTextEdit {{
    background: #08202e;
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px;
    selection-background-color: {ACCENT_DARK};
    selection-color: #04222f;
}}

/* ============================================================
   列表 / 树 / 表格
   ============================================================ */
QListWidget, QTreeWidget, QTreeView, QTableWidget, QTableView {{
    background: #08202e;
    alternate-background-color: #0b2a3c;
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    gridline-color: {BORDER};
    selection-background-color: {ACCENT_DARK};
    selection-color: #04222f;
    outline: none;
}}

QListWidget::item, QTreeWidget::item {{
    padding: 4px 6px;
    border-radius: 4px;
}}

QListWidget::item:hover, QTreeWidget::item:hover, QTableWidget::item:hover {{
    background: {BG_HOVER};
}}

QTableWidget::item {{
    padding: 4px;
}}

QHeaderView::section {{
    background: {BG_RAISED};
    color: {ACCENT};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    padding: 6px 8px;
    font-weight: bold;
}}

QHeaderView::section:hover {{
    background: {BG_HOVER};
}}

QTableCornerButton::section {{
    background: {BG_RAISED};
    border: 1px solid {BORDER};
}}

/* ============================================================
   勾选 / 滑块 / 进度
   ============================================================ */
QCheckBox, QRadioButton {{
    color: {TEXT};
    spacing: 6px;
}}

QCheckBox::indicator, QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {BORDER_LIGHT};
    border-radius: 3px;
    background: {BG_RAISED};
}}

QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
    border-color: {ACCENT};
}}

QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
}}

QRadioButton::indicator {{
    border-radius: 8px;
}}

QSlider::groove:horizontal {{
    height: 5px;
    background: {BG_RAISED};
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 {ACCENT_DARK}, stop:1 {ACCENT});
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: #ffffff;
    border: 2px solid {ACCENT};
    width: 13px;
    height: 13px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background: {ACCENT};
    border-color: #ffffff;
}}

QProgressBar {{
    background: {BG_RAISED};
    border: 1px solid {BORDER};
    border-radius: 6px;
    text-align: center;
    color: {TEXT};
    height: 16px;
}}

QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 {ACCENT_DARK}, stop:1 {SUCCESS});
    border-radius: 5px;
}}

/* ============================================================
   滚动条
   ============================================================ */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_LIGHT};
    border-radius: 5px;
    min-height: 24px;
}}
QScrollBar::handle:vertical:hover {{
    background: {ACCENT_DARK};
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER_LIGHT};
    border-radius: 5px;
    min-width: 24px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {ACCENT_DARK};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0; height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: transparent;
}}

QScrollArea {{
    background: transparent;
    border: none;
}}

/* ============================================================
   停靠面板 / 分割条
   ============================================================ */
QDockWidget {{
    color: {TEXT};
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}}

QDockWidget::title {{
    background: {BG_RAISED};
    padding: 6px 10px;
    border: 1px solid {BORDER};
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: bold;
    color: {ACCENT};
}}

QSplitter::handle {{
    background: {BORDER};
}}
QSplitter::handle:horizontal {{
    width: 3px;
}}
QSplitter::handle:vertical {{
    height: 3px;
}}
QSplitter::handle:hover {{
    background: {ACCENT};
}}

/* ============================================================
   菜单 / 状态栏 / 提示
   ============================================================ */
QMenuBar {{
    background: {BG_DEEP};
    color: {TEXT};
    padding: 2px;
}}

QMenuBar::item {{
    background: transparent;
    padding: 6px 12px;
    border-radius: 4px;
}}

QMenuBar::item:selected {{
    background: {BG_HOVER};
}}

QMenu {{
    background: {BG_PANEL};
    color: {TEXT};
    border: 1px solid {BORDER_LIGHT};
    border-radius: 6px;
    padding: 4px;
}}

QMenu::item {{
    padding: 6px 24px 6px 16px;
    border-radius: 4px;
}}

QMenu::item:selected {{
    background: {ACCENT_DARK};
    color: #04222f;
}}

QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}

QStatusBar {{
    background: {BG_DEEP};
    color: {TEXT_MUTED};
    border-top: 1px solid {BORDER};
}}

QStatusBar QLabel {{
    color: {TEXT};
    padding: 0 6px;
}}

QToolTip {{
    background: {BG_RAISED};
    color: {TEXT};
    border: 1px solid {ACCENT_DARK};
    border-radius: 4px;
    padding: 4px 8px;
}}

/* ============================================================
   标签与画布
   ============================================================ */
QLabel {{
    color: {TEXT};
    background: transparent;
}}

QLabel[role="hint"] {{
    color: {TEXT_MUTED};
}}

QLabel[role="heading"] {{
    color: {ACCENT};
    font-size: 15px;
    font-weight: bold;
}}

QWidget#mapCanvas, QWidget#monitorVisual,
QWidget#processVisual, QWidget#modelVisual {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}

QTextBrowser#metadataView {{
    background: #08202e;
    border: 1px solid {BORDER};
    border-radius: 6px;
}}

QGroupBox#datasetGroup {{
    background: rgba(10, 42, 60, 0.9);
}}

/* ============================================================
   AI 助手面板
   ============================================================ */
QDockWidget#aiAssistantDock::title {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #0f4c66, stop:1 {BG_RAISED});
    color: {ACCENT};
}}

QTextEdit#aiTranscript {{
    background: #061a26;
    border: 1px solid {BORDER_LIGHT};
    border-radius: 6px;
    font-size: 12px;
}}

QLineEdit#aiInput {{
    background: {BG_RAISED};
    border: 1px solid {BORDER_LIGHT};
    border-radius: 6px;
    padding: 7px 10px;
}}

QLineEdit#aiInput:focus {{
    border: 1px solid {ACCENT};
}}

QLabel#aiStatus {{
    color: {TEXT_MUTED};
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 5px 8px;
}}
"""
