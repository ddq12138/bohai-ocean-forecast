# 界面主题与 AI 能力说明

> 本文记录 2026-12-04 这次「界面统一化 + AI 功能补全」的改动。
> 相关文件：`forecast_system/ui_theme.py`、`forecast_system/llm/*`

---

## 一、界面主题：为什么之前"没有颜色"

### 根因

`Main_test.py` 内置的 `ocean_style` 里有一行：

```css
background-image: repeating-linear-gradient(-5deg, transparent, ...);
```

Qt Style Sheet 只支持 `qlineargradient` / `qradialgradient` / `qconicalgradient`，
**不支持 CSS 的 `repeating-linear-gradient`**。这一行的存在导致 Qt **静默丢弃整份样式表**
（不报错、不警告），界面退回系统默认的白灰配色。

### 实测证据

用 Qt 的 `QWidget.grab()` 直接渲染窗口，统计像素（排除屏幕截图误差）：

| 情况 | 平均 RGB | 纯白占比 |
|---|---|---|
| 应用原版 `ocean_style` | (238,234,229) | 39.0% |
| **完全不应用样式（对照组）** | (238,234,229) | 39.0% |
| 移除 `repeating-linear-gradient` 后 | (51,82,102) | 10.5% |
| **本次重做主题后** | **(17,46,63)** | **0.0%** |

前两行完全相同，证明原样式表 100% 被丢弃。

### 还有其他不协调的地方

| 问题 | 影响 |
|---|---|
| 5 处 `setStyleSheet("color: black;")` | 深蓝底上的黑字，几乎看不见（数据处理页的标签） |
| 样式表只覆盖 35 个选择器 | QSlider / QCheckBox / QScrollBar / QMenu / QDockWidget / 表格隔行等全无样式 |
| 6 个选择器指向从未设置的 objectName | `#loadedDatasetList`、`#variablesTree`、`#monitorVisual` 等规则永远不生效 |
| 无 hover / pressed / disabled 三态 | 交互反馈缺失 |

---

## 二、新主题做了什么

样式表从主窗口里抽出成独立模块 `ui_theme.py`（11419 字节），改用一个统一的
设计变量表，换肤只改顶部 6 个常量即可。

### 配色系统

| 变量 | 值 | 用途 |
|---|---|---|
| `BG_DEEP` | `#071a28` | 最底层、状态栏、菜单栏 |
| `BG_PANEL` | `#0d2b3e` | 标签页面板 |
| `BG_RAISED` | `#123a52` | 抬升块（输入框、未选中 tab） |
| `BG_HOVER` | `#17506e` | 悬停 |
| `BORDER` / `BORDER_LIGHT` | `#1d5473` / `#2a6f92` | 描边层级 |
| `TEXT` / `TEXT_MUTED` | `#e6f3fa` / `#9fc3d6` | 正文 / 次要文字 |
| `ACCENT` / `ACCENT_DARK` | `#38bdf8` / `#0ea5e9` | 主高亮 |
| `SUCCESS` / `WARN` / `DANGER` | `#34d399` / `#fbbf24` / `#f87171` | 语义色 |

### 覆盖范围（相比原来 35 条规则）

新增/重做的控件样式：

- **按钮**：默认 + `primary` / `danger` / `ghost` 三种 `variant` 变体（用
  `btn.setProperty("variant", "primary")` 调用），全部带 hover / pressed / disabled
- **输入类**：QLineEdit / QComboBox / QSpinBox / QDoubleSpinBox / QDateEdit，
  含焦点态、下拉箭头、下拉列表
- **列表与表格**：QListWidget / QTreeWidget / QTableWidget，
  统一隔行色 + 表头样式 + 选中态
- **勾选与滑块**：QCheckBox / QRadioButton 自绘指示器；QSlider 渐变轨道 + 圆形滑块
- **滚动条**：细窄样式，隐藏上下箭头
- **停靠面板**：QDockWidget 标题栏、AI 面板专属渐变标题
- **菜单与提示**：QMenuBar / QMenu / QToolTip / QStatusBar
- **分割条**：QSplitter 悬停高亮

### 修掉的冲突

5 处 `color: black` 统一改为 `#d8ecf7`，深蓝底上可读。

---

## 三、AI 能力补全

### 3.1 工具从 7 个 → 10 个

| 工具 | 作用 |
|---|---|
| `list_variables` | 列出变量与时效 |
| `basin_series` | 全海域 7 天均值序列 |
| `region_series` | 指定区域 7 天序列 |
| `spatial_stats` | 某天空间统计 |
| `top_regions` | 热点 / 冷点区域 |
| `compare_days` | 两个时效的空间变化 |
| **`forecast_summary`** | **一次返回全部变量摘要（省好几轮调用）** |
| **`find_anomalies`** | **中位数 + MAD 稳健异常检测，给 z 分数** |
| **`variable_correlation`** | **两变量空间 / 时间相关性（Pearson r）** |
| `retrieve_cases` | 历史误差 RAG 检索 |

`find_anomalies` 用中位数 + MAD 而不用均值 + 标准差，是因为海域里少量极端值
会把均值和标准差一起拉偏，导致真正的异常被淹没。

### 3.2 界面新功能

| 功能 | 说明 |
|---|---|
| **流式输出** | 回答逐字出现。客户端解析 `delta.content` 与 `delta.tool_calls`，流式下仍保留工具调用 |
| **停止** | 在轮次边界中断（`should_stop` 回调），不会硬杀线程 |
| **设置对话框** | 切换服务商（deepseek / openai / ollama / custom）、接口地址、模型名、温度、最大 token |
| **工具开关** | 10 个工具逐个勾选，缩窄模型行动空间（例如只允许只读查询） |
| **生成周报** | 本地先汇总成 Markdown 骨架并落盘，再让模型补 150 字解读，最后合并写回 |
| **导出报告** | 问题 + 结论 + 工具轨迹 + 数据来源提示 |
| **保存/加载会话** | JSON 持久化，下次继续 |
| **耗时统计** | 每次请求显示耗时、工具调用次数、输出字符数 |

### 3.3 关于"技能（skill）"的落地方式

大模型侧的「技能」在这个项目里落成了三层：

1. **工具层（Tool）**——模型可调用的确定性函数，负责取数与计算（10 个）；
2. **知识层（RAG）**——195 条来自项目真实记录的知识，负责"这个结论可信吗"；
3. **提示层（Prompt）**——角色设定 + 领域背景 + 输出约束，负责"怎么讲"。

三者分工明确：工具保证**数字可追溯**，RAG 保证**结论有依据**，
Prompt 保证**表达可读**。这也是比"把所有统计塞进 prompt"更工程化的做法。

### 3.4 让大模型真正驱动小模型（Agentic 执行）

之前的 AI 只能**读**已有的预报结果，是个"解说员"。现在它可以**执行**：

| 新工具 | 作用 |
|---|---|
| `model_status` | 查询设备（CPU/GPU）、可用模型数、输入数据是否就绪、SST 来源 |
| `predict_regions` | **真正调用 DTS 小模型推理**，结果自动回填界面并重绘 |

接线方式：

```
用户：「帮我用 DTS 把 0_8 和 4_4 重新预测一遍」
  → 模型先调 model_status 确认可跑
  → 再调 predict_regions(regions="0_8,4_4")
  → ForecastRunner 加载 .model 权重、跑 7 天推理（真实 torch 计算）
  → 结果经 on_results 回调写回 ModelPredictionWidget 并刷新画布
  → 模型基于返回的紧凑统计作答
```

关键设计：

1. **结果剪枝**——7×80×80 的数组不回传给模型，只回传日均值、极值、格点数等统计，
   避免上下文爆炸；
2. **规模约束**——`max_regions` 上限 20，默认 6，防止一次调用把界面卡住；
3. **无 runner 时优雅报错**——单测环境没有 torch，工具返回明确的 error 而不是崩溃；
4. **运行器惰性构造**——面板首次调用才建 `ForecastRunner`，不拖慢启动。

实测（真实调用 DeepSeek + 真实 torch 推理）：

```
耗时 8.2s | 轮数 3 | 工具调用 2 次
  - model_status({})
  - predict_regions({'regions': '0_8,4_4'})

SST    shape=(7,80,80) 海域格点=350 范围[277.82, 281.35] K
盐度    范围[30.07, 30.58] PSU
密度    范围[1021.48, 1023.46] kg/m³
```

模型不仅列出了数字，还自己换算了摄氏度、并指出"温度升高 + 盐度降低 + 密度降低
方向一致，物理上自洽"，同时提醒"本次为 CPU 推理且 SST 来自备份"。


---

## 四、验证方式

```powershell
cd I:\game\forecast_system
set PATH=D:\Anaconda\Library\bin;%PATH%
set KMP_DUPLICATE_LIB_OK=TRUE
set QT_QPA_PLATFORM=offscreen
python -c "import Main_test"          # 主题可加载
python llm/selftest.py               # 32 项断言
python e2e_check.py --regions 3      # 端到端 16 项
```

界面外观可用无头渲染自检：

```python
w = MarineApp(); w.resize(1240,720); w.show()
w.grab().save("shot.png")   # 平均 RGB 应为深蓝 (17,46,63)、纯白 0%
```
