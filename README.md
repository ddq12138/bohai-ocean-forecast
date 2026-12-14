# 渤海海洋环境智能预报系统

> 面向渤海的**区域化深度学习预报 + LLM Agent 分析层**，包含 PyQt 桌面端、FastAPI 服务与 React/TypeScript Web 客户端。

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15-41CD52)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?logo=fastapi&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178C6?logo=typescript&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.6-1C3C3C)

---

## 一句话

把渤海 80×80 网格切成 100 个 8×8 瓦片（65 个含海域），每个瓦片一套深度学习模型，
输入 21 天历史观测、输出未来 7 天逐日场；在其之上构建 **LLM Agent 分析层**，
让大模型能自主调用 12 个工具查询预报、核对历史误差，并通过 API / Web 端对外提供服务。

---

## 亮点速览（都有实测数字）

| 维度 | 内容 |
|---|---|
| **预报模型** | 区域化多变量时空回归，65 个瓦片模型，单模型 2,048,561 参数 |
| **物理约束** | 海水状态方程 `D = aS + bT + c` 做跨变量耦合 + 代数互推，保证温盐密物理自洽 |
| **LLM 工具** | 12 个 function calling 工具，支持自然语言触发真实模型推理 |
| **多 Agent** | LangGraph 实现 Supervisor + 数据/模型/分析三个专职 Agent |
| **记忆** | 短记忆按 token 预算压缩（实测 536 → 53 token），长记忆跨会话持久化 |
| **评估** | 30 条 golden set：任务成功率 **96.7%**、工具召回 **96.7%**、越权调用 **0** |
| **可观测性** | 每次运行落 JSONL trace（llm / tool / rag 三类 span），可回放 |
| **护栏** | 调用预算、参数夹紧、HITL 确认、提示注入扫描 |
| **服务化** | FastAPI：`/chat`、`/chat/stream`(SSE)、`/tools`、`/health`、`/traces/latest` |
| **前端** | React 18 + TypeScript(strict) + Vite，构建产物 155 kB（gzip 51 kB） |
| **测试** | 45 项离线自测（不需要 GPU / 网络 / GUI） |

---

## 系统架构

```
                    ┌─────────────────────────────────────────┐
   Copernicus       │            数据流水线 (5 步)              │
   Marine API  ───► │ 预处理 → 翻转 → 重采样80×80+掩膜          │
   (6 类产品)        │        → 去均值(距平) → 区域切片10×10     │
                    │                 │ 仅密度做 VMD 3 模态     │
                    └─────────────────┼───────────────────────┘
                                      ▼
                    ┌─────────────────────────────────────────┐
                    │      区域化预报模型 STF_DFN × 65          │
                    │  3D卷积编码 → 物理耦合 → Transformer      │
                    │       → 7 个标量 → 展开 7×8×8            │
                    │       → 加气候态 → 乘陆地掩膜             │
                    └─────────────────┬───────────────────────┘
                                      ▼
        ┌─────────────────────────────┼─────────────────────────────┐
        ▼                             ▼                             ▼
 ┌─────────────┐            ┌──────────────────┐          ┌─────────────────┐
 │ PyQt 桌面端  │            │  FastAPI 服务     │          │ React + TS 前端  │
 │ 5 Tab + AI  │            │  /chat /stream   │◄────────►│ 对话/工具/轨迹    │
 │ 侧栏          │            │  /tools /health  │          │                 │
 └──────┬──────┘            └────────┬─────────┘          └─────────────────┘
        │                            │
        └────────────┬───────────────┘
                     ▼
        ┌──────────────────────────────────────────┐
        │          LLM Agent 层 (llm/)              │
        │  12 工具 · RAG 195 条 · 分层记忆           │
        │  LangGraph 多 Agent · 评估 · 追踪 · 护栏   │
        └──────────────────────────────────────────┘
```

---

## 目录结构

```
.
├── forecast_system/            # 第二代：集成预报系统（主力）
│   ├── Main_test.py            #   PyQt 主窗口（5 个 Tab）
│   ├── model_prediction_widget.py  # 「模型预测」页：预报 + 可视化
│   ├── ocean_models_DTS.py     #   DTS 模型（密度/温度/盐度，物理约束）
│   ├── ocean_models_COP.py     #   COP 模型（叶绿素/溶解氧/初级生产力）
│   ├── model_runtime.py        #   模型运行器（GUI/CLI/AI 共用）
│   ├── run_forecast.py         #   命令行批量预报
│   ├── diagnostics.py          #   不依赖真值的模型行为诊断
│   ├── e2e_check.py            #   端到端验收（16 项）
│   ├── ui_theme.py             #   统一深色主题
│   ├── splash.py               #   动画启动闪屏
│   ├── llm/                    #   ★ 大模型层
│   │   ├── tools.py            #     12 个工具 + 护栏接入
│   │   ├── agent.py            #     手写 agent 循环（对照组）
│   │   ├── graph_agent.py      #     LangGraph 多 Agent
│   │   ├── memory.py           #     分层记忆
│   │   ├── rag.py              #     TF-IDF 检索
│   │   ├── guardrails.py       #     护栏 + 注入扫描
│   │   ├── tracing.py          #     JSONL span 追踪
│   │   ├── client.py           #     OpenAI 兼容客户端（流式/重试）
│   │   ├── chat_widget.py      #     PyQt 聊天面板
│   │   ├── evals/              #     评估集与跑批
│   │   └── selftest.py         #     45 项离线自测
│   └── service/api.py          #   FastAPI 服务
├── client-ts/                  # React + TypeScript 前端
├── v2_app/                     # 2.0 界面壳（复用 forecast_system 后端）
├── PYQTUIv7/                   # 第一代：单要素预报 + 数据处理
├── docs/                       # 分析文档、面试材料、验收报告
└── requirements.txt
```

> 数据（`*.npy` / `*.nc`）、模型权重（`*.model`）、`runs/`、`node_modules`、`tools/` 均不入库。

---

## 快速开始

### 方式 A：桌面端（PyQt）

```powershell
cd forecast_system
.\启动界面.bat          # 自动处理 DLL 路径与 OpenMP 冲突
```

需要环境变量 `DEEPSEEK_API_KEY` 才能使用右侧 AI 面板。

### 方式 B：服务 + Web（推荐演示）

```powershell
# 终端 1：后端
cd forecast_system
.\启动服务.bat                       # uvicorn → http://127.0.0.1:8000

# 终端 2：前端
cd client-ts
.\启动前端.bat                       # vite → http://localhost:5173
```

首次运行会安装前端依赖（约 1–2 分钟）。接口文档见 <http://127.0.0.1:8000/docs>。

### 方式 C：纯命令行

```powershell
cd forecast_system
python run_forecast.py --limit 5     # 批量预报，输出 npy + PNG + report.json
python diagnostics.py --regions 12   # 模型行为诊断
python llm/selftest.py               # 45 项自测
python llm/evals/runner.py --mock    # 评估跑批（假模型，零成本）
python e2e_check.py --regions 3      # 端到端验收
```

### 环境说明

| 项 | 说明 |
|---|---|
| Python | Anaconda 3.9（需把 `Library\bin` 加入 PATH，否则 numpy/ssl 缺 DLL） |
| OpenMP | Anaconda MKL 与 PyTorch 冲突时设 `KMP_DUPLICATE_LIB_OK=TRUE` |
| 前端 | 内置 `tools/`（Node 24 + pnpm 11），无需系统安装 |

---

## LLM Agent 层

### 12 个工具

| 类别 | 工具 |
|---|---|
| 取数 | `list_variables` `basin_series` `region_series` `spatial_stats` `top_regions` `compare_days` `forecast_summary` |
| 分析 | `find_anomalies`（中位数+MAD 稳健检测）`variable_correlation`（空间/时间） |
| 状态 | `model_status` `predict_regions`（**触发真实推理**） |
| 知识 | `retrieve_cases`（历史误差 RAG） |

### 三种编排（可对比）

| 编排 | 说明 |
|---|---|
| 手写循环 | `agent.py`，工具全集暴露，延迟低 |
| LangGraph | `graph_agent.py`，Supervisor + 3 个专职 Agent，工具按角色切分 |
| 单次摘要 | `chat_widget.py` 的一键解读 |

**实测 A/B（30 条 golden set，真实 DeepSeek）**：

| 指标 | 手写循环 | LangGraph |
|---|---|---|
| 任务成功率 | **96.7%** | 93.3% |
| 工具精度 | 54.6% | **81.7%** |
| F1 | 0.643 | **0.856** |
| LLM 调用次数 | **2.2** | 5.87 |
| 平均延迟 | **5.39 s** | 10.1 s |
| 越权调用 | 0 | 0 |

> 结论：角色分工显著降低误调（+27pp），代价是调度开销约 2 倍——用算力换可控性。

### 工程基础设施

| 模块 | 能力 |
|---|---|
| `evals/` | 30 条 golden set，四指标（成功率/精度/召回/越权），`--mock` 零成本模式 |
| `tracing.py` | 每次运行落 JSONL，记录 llm / tool / rag 三类 span，可回放 |
| `guardrails.py` | 调用预算、参数夹紧、HITL 确认、注入扫描；无确认通道时默认拒绝 |
| `memory.py` | 短记忆 token 预算压缩 + 长记忆持久化检索 |

---

## 预报模型

两套模型共用骨架 `STF_DFN`：

```
5 路输入 (B,21,8,8) → 3D 卷积编码（时间当深度维）
  → 三级尺度特征 (空间 7×7 / 5×5 / 3×3)
  → 物理耦合 + 交叉门控 + 拼接
  → Transformer ×3 支路（6 层，d_model=16，2 头，d_ff=40）
  → 7 个标量 → 展开 7×8×8 → 加气候态 → 乘掩膜
```

| | DTS（物理约束） | COP（数据驱动） |
|---|---|---|
| 变量 | 密度 / 温度 / 盐度 | 叶绿素 / 溶解氧 / 初级生产力 |
| 输入 | 5 路（VMD 3 模态 + SST + SSS） | 3 路 |
| 跨变量融合 | 状态方程 + 交叉门控 + 代数互推 | ConvLSTM + 注意力门控 |
| 尺度权重 | 固定 1/3 | 可学习 softmax |
| 参数 | 2,048,561（输出头占 94.8%） | ≈1.35 M |

> 参数分布实测：卷积 61,254（3.0%）、Transformer 44,784（2.2%）、输出头 1,942,523（94.8%）。

---

## 已修复的典型缺陷（节选）

| 缺陷 | 影响 |
|---|---|
| 样式表使用 Qt 不支持的 `repeating-linear-gradient` | 整份 QSS 被静默丢弃，界面失去配色 |
| VMD 文件名前缀写错（`vmd1_day_001.npy` vs `day_001.npy`） | 21 天输入全部喂了同一个文件 |
| 输出头 8 层线性无激活 | 94.8% 参数等价于单层，无表达能力 |
| Transformer 无位置编码 | 序列顺序信息丢失 |
| `normalize_tensor` min/max 写反 | 归一化符号翻转 |
| 交叉项分母无 epsilon | `S=T=0` 时产生 NaN |
| 全部 `.cuda()` 硬编码 | 无 GPU 机器直接崩 |
| 预测失败仍 emit 空字典 | 界面显示「预测完成」，失败被伪装成功 |
| 缺失日期用 `sorted()[-1]` 兜底 | 静默重复同一文件 |

---

## 已知限制（诚实说明）

| 限制 | 说明 |
|---|---|
| **无训练脚本** | 仓库只有模型定义与推理；训练在服务器完成，脚本未保留，因此不可复现训练、无法做消融 |
| **无 persistence 基线** | 没有与"预测值=当天值"对比，精度数字无法解读 |
| **模型向气候态收缩** | 诊断显示预测距平幅度仅为观测的 5%–18%，预报信号弱 |
| **COP 权重缺失** | 生化三要素模型目录损坏，当前只能跑物理三要素 |
| **SST 数据来自备份** | 与盐度/密度时相不一致，结果仅用于验证链路 |
| **TF-IDF 而非向量检索** | 195 条知识库规模下够用；到几千条应换向量库 |
| **服务无鉴权** | 内网/本机演示；上生产需 API Key 与限流 |

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/analysis/models.md`](docs/analysis/models.md) | DTS/COP 逐层张量推导、注意力数学定义、参数量手算 |
| [`docs/analysis/forecast_system_ui.md`](docs/analysis/forecast_system_ui.md) | 界面控件树、数据流、线程模型、技术债清单 |
| [`docs/analysis/pyqtui_v7.md`](docs/analysis/pyqtui_v7.md) | 第一代工程全解 |
| [`docs/网络结构讲解.md`](docs/网络结构讲解.md) | 网络结构口述稿 + 高频追问应对 |
| [`docs/Agent工程化补充.md`](docs/Agent工程化补充.md) | 评估/追踪/护栏的设计与实测 |
| [`docs/大模型岗位能力对齐.md`](docs/大模型岗位能力对齐.md) | 对照岗位 JD 的能力矩阵 |
| [`docs/验收报告.md`](docs/验收报告.md) | 全流程验收记录（16 项） |
| [`docs/面试拷打与应答.md`](docs/面试拷打与应答.md) | 面试问题与应答手册 |
| [`docs/界面主题与AI能力.md`](docs/界面主题与AI能力.md) | 主题设计与 AI 功能说明 |
| [`docs/git入门.md`](docs/git入门.md) | Git 基本操作 |

---

## 依赖

```bash
pip install -r requirements.txt
```

前端依赖由 `client-ts/启动前端.bat` 自动安装。

---

## 致谢

数据来源：[Copernicus Marine Service](https://marine.copernicus.eu/)。
国赛作品《大模型驱动的海洋环境智能预报系统》获"华为杯"中国研究生人工智能创新大赛全国三等奖。
