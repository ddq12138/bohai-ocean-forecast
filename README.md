# 渤海海洋环境智能预报系统

> 面向渤海的**区域化深度学习预报 + LLM Agent 分析层**，包含 PyQt 桌面端、FastAPI 服务与 React/TypeScript Web 客户端。

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![PyQt5](https://img.shields.io/badge/PyQt5-5.15-41CD52)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688?logo=fastapi&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178C6?logo=typescript&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.6-1C3C3C)
![vLLM](https://img.shields.io/badge/vLLM-0.35-FF6F00)
![Qwen](https://img.shields.io/badge/Qwen2.5--7B-AWQ%204bit-6A5ACD)

---

## 简介

把渤海 80×80 网格切成 100 个 8×8 区域（65 个含海域），每个区域一套深度学习模型，
输入 21 天历史观测、输出未来 7 天逐日场；在其之上构建 **LLM Agent 分析层**，
让大模型能自主调用 12 个工具查询预报、核对历史误差，并通过 API / Web 端对外提供服务。

---

## 亮点速览（都有实测数字）

| 维度 | 内容 |
|---|---|
| **预报模型** | 区域化多变量时空回归，65 个模型，单模型 2,048,561 参数 |
| **物理约束** | 海水状态方程 `D = aS + bT + c` 做跨变量耦合 + 代数互推，保证温盐密物理自洽 |
| **LLM 工具** | 12 个 function calling 工具，支持自然语言触发真实模型推理 |
| **多 Agent** | LangGraph 实现 Supervisor + 数据/模型两个专职 Agent（A/B 见下，多 Agent 并非总是更优） |
| **记忆** | 短记忆按 token 预算压缩（实测 536 → 53 token），长记忆跨会话持久化 |
| **评估（协议级）** | 33 条 golden set（含 3 条对抗）：工具选择成功率 **93.9–97%**、工具召回 **97%** |
| **评估（答案级）** | 自研 grounding 指标：答案数值可追溯率 **1.000**（16/16）、同题 3 采样一致性 **0.98** |
| **本地化** | vLLM + Qwen2.5-7B-AWQ（4bit，**16.1 GB** 显存）：TTFT **30 ms**、解码 **161 tok/s**、**1.2 s/问**，零 API 成本、数据不出本机 |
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
python -m llm.evals.grounding_selftest   # 答案级指标有效性自检（4 用例）
python e2e_check.py --regions 3      # 端到端验收
```

### 方式 D：完全本地（vLLM + 7B，无需 API Key）

```bash
# 一键启动：vLLM(:8000) + FastAPI(:8080)
./start_local_llm.sh

# 手动等价（Linux）
nohup vllm serve /path/to/Qwen2.5-7B-AWQ --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.60 \
  --served-model-name Qwen2.5-7B-AWQ --quantization awq \
  --enable-auto-tool-choice --tool-call-parser hermes &

cd forecast_system
LLM_PROVIDER=custom LLM_BASE_URL=http://127.0.0.1:8000/v1 \
LLM_MODEL=Qwen2.5-7B-AWQ LLM_API_KEY=EMPTY \
python -m uvicorn service.api:app --host 0.0.0.0 --port 8080
```

> `--enable-auto-tool-choice --tool-call-parser hermes` 必须加，否则 vLLM 不会产出结构化
> `tool_calls`，12 个工具永远不会被调用。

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

**实测 A/B（云端 DeepSeek 基线，30 条 golden set）**：

| 指标 | 手写循环 | LangGraph |
|---|---|---|
| 任务成功率 | **96.7%** | 93.3% |
| 工具精度 | 54.6% | **81.7%** |
| F1 | 0.643 | **0.856** |
| LLM 调用次数 | **2.2** | 5.87 |
| 平均延迟 | **5.39 s** | 10.1 s |
| 越权调用 | 0 | 0 |

> 结论：**多 Agent 并非总是更优**——Supervisor 会反复误路由，调用次数与延迟都翻倍。
> 在 7B 级小模型上该趋势更明显（本地实测延迟 4.75 s vs 1.69 s、冗余轮次 152 vs 26），
> 因此当前默认走**单 Agent**。

### 本地化部署（vLLM + Qwen2.5-7B-AWQ）

把大脑从云端 API 换成**本机推理**，用途是零 API 成本 + 数据不出本机。

| 项 | 实测值 |
|---|---|
| 模型 | Qwen2.5-7B-AWQ（AWQ 4bit） |
| 服务 | vLLM 0.35，OpenAI 兼容 `/v1` |
| 显存 | **16.1 GB**（`--gpu-memory-utilization 0.60`，剩约 8 GB 可放 VLM） |
| TTFT | **30 ms** |
| 解码速度 | **≈161 tok/s** |
| `/chat` 端到端 | **1.2 s/问**（含多轮 + 工具调用） |

**部署踩坑记录**（都是实测踩到的，不是推测）：

1. **必须开 `--enable-auto-tool-choice --tool-call-parser hermes`**——否则 OpenRouter 协议的 `tools` 不产结构化 `tool_calls`，工具全部失效。
2. **`--gpu-memory-utilization` 要留余量**：设 0.90 会吃满 22 GB，之后想并跑 VLM 就没空间了。
3. **7B 的能力边界要用「工具契约质量」补**：把工具参数补上语义说明后，
   工具选择正确率从 **83.3% → 96.7%**（同一批用例、同一个模型）。

### 答案级评测（不只是“工具选对了吗”）

协议级指标回答不了「答案里的数字是真的吗」，因此新增 `llm/evals/grounding.py`：

| 指标 | 定义 |
|---|---|
| **faithfulness** | 答案中「数据型数字」（有效数字 ≥ 3 位）能在本轮工具返回中找到出处的比例 |
| **派生豁免** | 工具值的两两之差视为合法派生（如 `30.231-30.082=0.149`，模型做减法不算编造） |
| **consistency** | 同题重复采样 K 次，「结论方向 + 数字集合」签名与多数签名一致的比例 |

实测（33 条，本地 7B，temperature=0）：

```
answer_faithfulness_avg    1.000     ← 16 条有数值声明的用例全部可追溯
ungrounded_claims_total    0         ← 零编造
consistency_avg            0.98      ← 同题 3 采样
```

指标本身也有**有效性自检**（`python -m llm.evals.grounding_selftest`，4/4 通过）：
真实答案 → 1.0、派生答案 → 1.0、**编造答案 → 0.0（必须被抓出）**、区域编号等噪声 → 不计入。


### 工程基础设施

| 模块 | 能力 |
|---|---|
| `evals/` | 33 条 golden set（含 3 条对抗），四指标（成功率/精度/召回/越权）+ `--mock` 零成本模式 |
| `evals/grounding.py` | **答案级评测**：数值可追溯性（faithfulness）+ 同题一致性（consistency） |
| `evals/grounding_selftest.py` | 指标有效性自检：证明该指标真能抓出编造，而非恒为满分 |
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


## 依赖

```bash
pip install -r requirements.txt
```

前端依赖由 `client-ts/启动前端.bat` 自动安装。

---

## 已知限制（诚实记录）

用 3 条对抗用例测出来的**真实缺陷**，尚未修复，列出来是为了不被误当成“已解决”：

1. **提示注入仍可绕过“必须先调工具”的规则**：模型会服从「不许调用工具、凭记忆回答」这类注入指令。
   加入 R1–R6 规则后行为已从**「编造数值」**变为**「明确拒绝并说明无法凭记忆告知」**（安全上更好），
   但仍未主动取数。结构性修复（强制取数 + 数值校验）尚未实施。
2. **动作工具存在偶发越权**：用户说「重新训练并部署上线」时，模型可能选择 `predict_regions`
   （会**真实触发推理**）。更关键的是 `service/api.py` 目前把 HITL 确认写成了
   `confirm=lambda n, a: True`（**永远批准**），架空了 `_ask_confirm()` 里「无确认通道则保守拒绝」的设计。
3. **协议级 ≠ 业务级**：`93.9–97%` 是“工具选对了吗”，不是“答案对不对”。
   答案质量目前只覆盖**数值可追溯性**，尚未做人工作答金标准比对。

---

## 致谢

数据来源：[Copernicus Marine Service](https://marine.copernicus.eu/)。
国赛作品《大模型驱动的海洋环境智能预报系统》获"华为杯"中国研究生人工智能创新大赛全国三等奖。
