# 渤海海洋环境智能预报系统（BOHAI Ocean Forecast System）

渤海（BOHAI）海域海洋环境要素的**区域化智能预报系统**：从 Copernicus Marine 拉取卫星/再分析数据，经过统一的预处理流水线（重采样 → 去均值 → VMD 分解 → 10×10 区域切片），用两套深度学习模型分别预报**物理三要素**与**生化三要素**未来 7 天的逐日场，最后在 PyQt5 桌面端做时空可视化，并可调用大模型对预报结果做现象解释。

本仓库由**两代工程**组成，它们共用同一套"80×80 底图 + 10×10 区域切片"的数据范式：

| 工程 | 时间 | 定位 | 说明 |
|---|---|---|---|
| [`forecast_system/`](forecast_system/) | 2025-07 | **第二代 · 集成预报系统** | 完整的"下载 → 处理 → 预报 → 可视化 → LLM 分析"闭环，双模型组（DTS / COP） |
| [`PYQTUIv7/`](PYQTUIv7/) | 2024-07 | **第一代 · UI v7** | 单要素（海表密度 SSD）预报桌面端，含独立的数据处理工具链与评估界面 |

详细代码级分析见 [`docs/analysis/`](docs/analysis/)：

- [`forecast_system_ui.md`](docs/analysis/forecast_system_ui.md) — 界面与业务层（含完整控件树、行号索引、线程模型）
- [`models.md`](docs/analysis/models.md) — DTS / COP 网络结构与张量逐维推导
- [`pyqtui_v7.md`](docs/analysis/pyqtui_v7.md) — 第一代工程全解（数据处理、界面、评估、打包）

---

## 目录

- [1. 系统架构总览](#1-系统架构总览)
- [2. 快速开始](#2-快速开始)
- [3. 目录结构](#3-目录结构)
- [4. 数据获取（Copernicus Marine）](#4-数据获取copernicus-marine)
- [5. 预处理流水线与命名规则](#5-预处理流水线与命名规则)
- [6. 区域划分与陆海掩膜](#6-区域划分与陆海掩膜)
- [7. 模型原理](#7-模型原理)
- [8. 预报与可视化链路](#8-预报与可视化链路)
- [9. 大模型现象分析](#9-大模型现象分析)
- [10. 两代工程对照](#10-两代工程对照)
- [11. 记录文件格式](#11-记录文件格式)
- [12. 已知问题与技术债](#12-已知问题与技术债)
- [13. 数据与运行环境说明](#13-数据与运行环境说明)

---

## 1. 系统架构总览

```mermaid
flowchart TD
    A[Copernicus Marine<br/>6 个 CMEMS 产品] -->|copernicusmarine<br/>open_dataset| B[原始 NetCDF]
    B --> C[step1 预处理<br/>NaN→0 / 取表层]
    C --> D[step2 翻转<br/>上下翻转 180°]
    D --> E[step3 重采样<br/>统一到 80×80 + 陆地掩膜]
    E --> F[step4 去均值<br/>减去气候态 → 距平场]
    F --> G{VMD 分解}
    G -->|仅密度 SSD| H[3 个模态<br/>mode_1/2/3]
    F --> I[step5 区域切片<br/>10×10 个 8×8]
    H --> I
    I --> J[(processed_data/<br/>step5_sliced/)]
    J --> K[模型预报]
    K --> L[DTS 组<br/>密度/温度/盐度]
    K --> M[COP 组<br/>叶绿素/溶解氧/初级生产力]
    L --> N[加回气候态均值 × 陆地掩膜<br/>→ 7 天 × 80×80 场]
    M --> N
    N --> O[PyQt5 桌面端<br/>6 个变量 Tab + 7 天滑块]
    N --> P[DeepSeek LLM<br/>现象解释]
```

**核心设计思想——"区域化 + 距平预报 + 气候态还原"**

1. **区域化**：不求一个全局大模型，而是把渤海 80×80 网格切成 100 个 8×8 瓦片，**每个瓦片单独训练一套权重**（`<row>_<col>.model`），把大范围空间异质性降解为大量小样本问题。
2. **距平预报**：网络只学"当前值 − 气候态均值"（`step4_deta`），降低输出动态范围；推理时再加回气候态均值场。
3. **直接多步**：输出头一次性给出 7 个预报时效，不做自回归滚动，避免误差累积。

---

## 2. 快速开始

### 2.1 依赖

```bash
pip install PyQt5 numpy scipy xarray netCDF4 matplotlib cartopy torch \
            vmdpy copernicusmarine requests xlsxwriter pandas
```

> `vmdpy`（变分模态分解）与 `cartopy`（地图投影）是两个相对小众但必需的依赖。

### 2.2 环境变量

大模型解释功能需要 DeepSeek API Key（**不要写进代码**）：

```bash
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-你的密钥"
# Linux / macOS
export DEEPSEEK_API_KEY="sk-你的密钥"
```

Copernicus 账号可通过界面输入，或使用环境变量：

```bash
export COPERNICUS_USERNAME="your_account"
export COPERNICUS_PASSWORD="your_password"
```

### 2.3 运行

```bash
# 第二代：集成预报系统
cd forecast_system
python Main_test.py

# 第一代：UI v7（需要额外的 RecordData/ TrainingModel/ 等目录，见 §12）
cd PYQTUIv7
python UI.py
```

> ⚠️ **必须从工程根目录启动**。代码中 `processed_data`、`regions_models_DTS`、`regions_models_COP`、`land_mask`、`mean_data` 全部是**相对当前工作目录**的路径，换目录即整条链路失效。

---

## 3. 目录结构

<details>
<summary>forecast_system/（第二代，代码 8 个文件）</summary>

```
forecast_system/
├── Main_test.py                     # 主窗口 4156 行：5 个 Tab + 数据下载/监测/处理 + AI 面板
├── Main_original.py                 # 旧副本（同源）
├── model_prediction_widget.py       # 「模型预测」Tab：全区域预报 + 可视化
├── model_prediction_widget_original.py
├── ocean_models_DTS.py              # DTS 模型定义（密度/温度/盐度）
├── ocean_models_COP.py              # COP 模型定义（叶绿素/溶解氧/初级生产力）
├── llm/                             # ★ 大模型层（Agent + RAG + function calling）
│   ├── config.py                    #   多服务商配置，密钥只读环境变量
│   ├── client.py                    #   OpenAI 兼容客户端（urllib，支持流式/工具调用/重试）
│   ├── tools.py                     #   7 个预报查询工具 + 注册表
│   ├── rag.py                       #   TF-IDF 检索（numpy 实现，无外部依赖）
│   ├── agent.py                     #   工具调用循环
│   ├── prompts.py                   #   提示词模板
│   ├── chat_widget.py               #   PyQt 聊天面板
│   └── selftest.py                  #   27 项自测（不需要 torch/PyQt5/网络）
├── 数据对齐检验.py                   # 预处理链路一致性自检脚本
├── npy可视化.py                      # 单个 npy 场快速出图
├── processed_data/                  # 【数据，未入库】预处理产物
├── processed_data_2025.1.1-2025.1.21/    # 【数据，未入库】历史日期段
├── processed_data_2025.6.27-2025.7.17/   # 【数据，未入库】
├── regions_models_DTS/              # 【模型，未入库】65 个 <row>_<col>.model
├── regions_models_COP/              # 【模型，未入库】（当前磁盘损坏，见 §13）
├── TXT_DTS/                         # 【数据，未入库】截面样本 txt
├── land_mask/                       # 【数据，未入库】陆地掩膜
└── mean_data/                       # 【数据，未入库】6 个变量气候态均值场
```

</details>

<details>
<summary>PYQTUIv7/（第一代）</summary>

```
PYQTUIv7/
├── UI.py                    # 主界面逻辑 640 行（uic 加载 BOHAI.ui）
├── BOHAI.ui                 # Qt Designer 界面定义 750 行
├── User_Data_Process.py     # 数据处理流水线 736 行
├── Predict.py               # 网络定义 + Dataset + 评估 593 行
├── Tools.py                 # 切片/旋转/文件读写工具 133 行
├── UI.spec                  # PyInstaller 打包配置
├── FitRecord.txt            # 拟合系数 a/b/c（65 行）
├── EvaluationRecord.txt     # 测试集 MAE/RMSE/MRE（65 行）
├── OceanNum.txt             # 各区域海域像素数（65 行）
├── RegionDivision.png       # 区域划分示意图
├── LandMaskData/            # 【数据，未入库】100 个 8×8 掩膜
├── SSDAverageData/          # 【数据，未入库】100 个 8×8 平均场
├── NC/                      # 【数据，未入库】原始 NetCDF
└── UserData/                # 【数据，未入库】约 27 万个切片 npy
```

</details>

---

## 4. 数据获取（Copernicus Marine）

`Main_test.py` 的 `MarineApp.DATASETS`（`Main_test.py:652-741`）内置 6 个 CMEMS 产品：

| 界面名称 | Dataset ID | 核心变量 | 时间范围 |
|---|---|---|---|
| 海表温度 | `METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2` | `analysed_sst` | 2008–2025 |
| 海表盐度/密度 | `cmems_obs-mob_glo_phy-sss_my_multi_P1D` | `sos`, `dos` | 1993–2023 |
| 海表盐度/密度 | `cmems_obs-mob_glo_phy-sss_nrt_multi_P1D` | `sos`, `dos` | 2024–2025 |
| 生物地球化学 | `cmems_mod_glo_bgc_my_0.25deg_P1D-m` | `chl`, `o2`, `nppv` | 1993–2022 |
| 生物地球化学 | `cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m` | `chl` | 2022–2025 |
| 生物地球化学 | `cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m` | `o2`, `nppv` | 2022–2025 |

**变量语义对照**（贯穿全项目的命名陷阱，务必先看这张表）：

| 代码目录名 | 物理量 | 出现位置 |
|---|---|---|
| `analysed_sst` | 海表温度 SST | 全项目一致 |
| `sos` | 海表盐度 SSS | 全项目一致 |
| `dos` | **海表密度 SSD**（⚠️ 不是溶解氧） | forecast_system，均值文件名里又叫 `ssd` |
| `chl` | 叶绿素 a | 生化组 |
| `o2` | 溶解氧 | 生化组（这里才是真正的溶解氧） |
| `nppv` | 净初级生产力 | 生化组 |

下载由 `DownloadWorker`（`Main_test.py:503-648`）在独立 `QThread` 中执行，支持多变量、任意时间窗与经纬度范围，产物按 `{dataset}_{variables}_{start}_{end}.nc` 落盘并注册到内存中的 `DatasetManager`。

---

## 5. 预处理流水线与命名规则

这是整个项目的**公共地基**，两代工程实现同一套思路。以 `forecast_system` 为例（`Main_test.py:2432-3289`），根目录为 `processed_data/<变量名>/`：

| 步骤 | 方法（行号） | 操作 | 产物 |
|---|---|---|---|
| step1 | `preprocess_variable` `:2582` | NaN→0；4 维数据取表层；补时间维 | `step1_preprocessed/.../day_001.npy` |
| step2 | `flip_data` `:2697` | **上下翻转**（`array[::-1]`），使数据方向与地图一致 | `step2_turned/day_001.npy` |
| step3 | `interpolate_data` `:2755` | `griddata(method='nearest')` 重采样到 **80×80**，再乘陆地掩膜 | `step3_processed/day_001.npy` |
| step4 | `compute_deta_data` `:2957` | **去均值**：`距平 = 当前值 − 气候态均值` | `step4_deta/day_001.npy` |
| step5 | `slice_data` `:3047` | 切成 **10×10 个 8×8** 瓦片 | `step5_sliced/{processed,deta}/<i>_<j>/day_001.npy` |
| VMD | `perform_vmd_decomposition` `:3186` | **仅对密度 `dos`** 逐像素分解为 3 个模态 | `step5_sliced/vmd/mode_<k>/<i>_<j>/day_001.npy` |

**为什么只对密度做 VMD？** 密度是温盐的非线性函数，且观测噪声大。VMD（变分模态分解）把密度距平的时间序列分解成 3 个频段分量：低频模态承载趋势，高频模态承载扰动。模型把 3 个模态作为 3 个独立输入通道（`f1m1/f1m2/f1m3`）再相加，等价于让网络**分频段建模后再合成**，比直接回归原始信号更稳定。

**为什么去均值？** 气候态均值场 `mean_data/<var>_avg_array_80_min.npy` 是多年平均的季节循环，属于"可以查表得到"的部分。让网络只学残差（距平），显著缩小输出动态范围，也让小样本训练更可行。推理时再加回（见 §8）。

> 一致性自检脚本 [`数据对齐检验.py`](forecast_system/数据对齐检验.py) 验证三条性质：距平可逆（`deta + avg == 原始`）、切片对齐（大图 `[39,39]` ↔ 瓦片 `[7,7]`，偏移 32 = 4×8 对应区域 `4_4`）、VMD 可重构（`mode1+mode2+mode3 == deta`）。

### 两代工程的预处理差异

| 项 | PYQTUIv7（第一代） | forecast_system（第二代） |
|---|---|---|
| 翻转方式 | 上下翻转 **+ 左右镜像**（`Tools.py:34-40`） | 仅上下翻转，镜像被注释（`Main_test.py:2683`） |
| 重采样 | 96→80 / 32→80 分支处理（`User_Data_Process.py:99-136`） | 通用 griddata 到 80 |
| VMD 参数 | `K=3, alpha=2000, tol=1e-7` | `K=3, alpha=0.2, tol=1e-9` |
| 落盘组织 | 按**区域 + 日期**双重目录（`_sliced_8_{Sign}\<row>_<col>\...`） | 按**区域**目录 + `day_%03d.npy` |
| 索引 | 每区域一个 `{region}_{FEATURE}.txt` 列路径 | 直接扫描目录 |

---

## 6. 区域划分与陆海掩膜

- **底图**：渤海 `[117.5°E, 121.5°E] × [37°N, 41°N]`，统一到 **80×80** 网格。
- **切块**：`8×8` 一块，共 `10×10 = 100` 块，编号 `{row}_{col}`（`0_0` … `9_9`），块 `(i,j)` 对应大图偏移 `(8i, 8j)`。
- **区域像素总数**：`8×8 = 64`。
- **有效海域区域：65 个**。100 个瓦片里有 **35 个位于纯陆地**（掩膜全 0），不参与建模。这一点在三个地方互相印证：
  1. `regions_models_DTS/` 恰好 **65 个** `.model` 文件（每个约 8 MB）；
  2. `PYQTUIv7/OceanNum.txt` 记录 65 个区域的海域像素数（最小值为 2）；
  3. 界面指标表 **66 行** = 65 个区域 + 1 行平均值。

  实测缺失的 35 个区域为：`0_0`–`0_7`、`1_0`–`1_6`、`2_0`–`2_4`、`3_0`–`3_3`、`4_0`、`7_0`、`8_0`–`8_2`、`9_0`–`9_2`、`9_7`–`9_9`，其 `land_mask/step5_sliced/<region>.npy` 全部为 0。

---

## 7. 模型原理

两套模型（`ocean_models_DTS.py` / `ocean_models_COP.py`）**共用同一套骨架** `STF_DFN`（时空融合网络），是同一架构的两个"变量组实例"。完整逐层推导见 [`docs/analysis/models.md`](docs/analysis/models.md)。

### 7.1 公共骨架

```
5 路(或 3 路) 输入 (B,21,8,8)
   ↓ 逐变量 3D 卷积编码器（时间维当作 Conv3d 的深度维）
L1 (B,3,20,7,7) → L2 (B,6,19,5,5) → L3 (B,9,18,3,3)   # 空间被逐步压到 1×1
   ↓ 跨变量融合（两组策略不同，见下）
   ↓ Encoder4/5/6 → 每级 (B,24,16,1,1) → 尺度加权融合
   ↓ Transformer × 3 支路（6 层，d_model=16，2 头，d_ff=40）
   ↓ MLP 回归头（384→350→…→7）
(1,7) 标量 → 展开成 7 张 8×8 场 → 加回气候态均值 → 乘陆地掩膜
```

**输出约定**：DTS 输出 `xd, xt, xs`，COP 输出 `xc, xo, xp`，形状均为 `(1, 7, 8, 8)` = `(batch, 预报时效, H, W)`。

### 7.2 DTS 组 —— 物理方程硬约束（密度 / 温度 / 盐度）

DTS = **D**ensity–**T**emperature–**S**alinity。海水密度是温盐的函数，可用线性化状态方程近似：

```
D = a·S + b·T + c
```

其中 `a, b, c` 由 `scipy.optimize.curve_fit` 对观测数据拟合（`ocean_models_DTS.py:437-445`），第一代工程则直接从 `FitRecord.txt` 读取（实测 `a ≈ 1.06–1.34`，`b ≈ −0.18–−0.15`）。

模型的物理约束体现在三处：

1. **输入侧**：5 路输入 = 密度距平的 3 个 VMD 模态 + SST 距平 + SSS 距平。
2. **特征侧**：每一级尺度都构造交叉项
   ```
   xf_bn = (S·|T| − T·|S|) / (|T|² + |S|²)   ∈ [−1, 1]
   ```
   这是一个"温盐反向程度"的归一化度量（S、T 同号时为 0，异号时取极值），用作门控去调制特征。
3. **输出侧**：由密度反解温度、由密度反解盐度，生成"互推"通道一起送入 Transformer：
   ```
   T = (D − a·S − c) / b
   S = (D − b·T − c) / a
   ```
   因此温度支路的 48 个 token = 24 个温度自身特征 + 24 个由密度反解的温度；盐度支路对称。**目的是保证三个要素的输出物理自洽**。

尺度融合采用**固定 1/3 等权平均**。

### 7.3 COP 组 —— 数据驱动软融合（叶绿素 / 溶解氧 / 初级生产力）

COP = **C**hlorophyll-a–**O**xygen–**P**rimary production。三者同属生化耦合系统，但**没有可用的解析方程**，因此改用数据驱动：

| 尺度 | 融合模块 | 说明 |
|---|---|---|
| L1 | `ConvLSTMFusion` | 卷积 LSTM，门控：`c_t = f⊙c_{t-1} + i⊙g`，`h_t = o⊙tanh(c_t)` |
| L2 / L3 | `aggregate_atm` | 双流注意力门控融合：`x ← Conv3d(x + ATM(x)⊙x)` |

关键模块：

- **`SpatialAttention3D`**：对通道做 avg/max 压缩后 `σ(Conv3d(2→1, k=(1,3,3)))` 生成空间注意力图（时间核宽度为 1，逐帧独立）。
- **`SpatioTemporalAttention`**：通道注意力（`AdaptiveAvgPool3d` 压缩空间后两层 1×1 卷积 + Sigmoid）与空间注意力的乘积。
- **可学习尺度权重**：9 个标量 `c1..c3, o1..o3, p1..p3`（初值 0.3/0.3/0.4）经 softmax 归一后加权三个尺度 —— 这是与 DTS 最本质的差异（DTS 是固定等权）。

### 7.4 两组模型对比

| 维度 | DTS | COP |
|---|---|---|
| 变量 | 密度 / 温度 / 盐度 | 叶绿素 / 溶解氧 / 初级生产力 |
| 输入 | **5 路**（VMD 3 模态 + SST + SSS） | **3 路**（每变量 1 场） |
| 跨变量耦合 | **物理方程**（状态方程 + 交叉项 + 代数反解） | **数据驱动**（ConvLSTM + 注意力门控） |
| 尺度融合 | 固定 1/3 等权 | 可学习 softmax 权重 |
| 参数量（估算） | ≈ 2.06 M | ≈ 1.35 M |
| 其中输出头占比 | ≈ 94% | ≈ 93% |
| 可解释性 | 强（系数可查、三要素可互推） | 弱（注意力权重无明确物理含义） |
| 输出 | `(1,7,8,8)` × 3 | `(1,7,8,8)` × 3 |

> ⚠️ **训练脚本不在本仓库内**。两个模型文件只有网络定义与推理封装，没有 `loss` / `optimizer` / 训练循环；`Predict.py`（第一代）里定义了 `Adam(lr=1e-4, weight_decay=1e-6)` 与 `StepLR(step_size=5, gamma=0.95)` 但从未被调用。**当前仓库只能复现推理，不能复现训练。**

---

## 8. 预报与可视化链路

推理入口是 `ModelPredictionWidget.PredictionThread`（`model_prediction_widget.py:698-1053`）：

```mermaid
sequenceDiagram
    participant UI as ModelPredictionWidget
    participant T as PredictionThread
    participant M as Model_DTS / Model_COP
    participant P as processed_data

    UI->>T: start_prediction()
    T->>P: 扫描 step5_sliced/deta/<i>_<j><br/>得到 valid_regions 与 available_dates
    loop 每个有效区域（最多 65 个）
        T->>P: 读取最近 21 天距平场
        Note over T: group1: sst/sos + dos 的 3 个 VMD 模态<br/>group2: chl/o2/nppv
        T->>M: 载入 <i>_<j>.model
        M-->>T: 输出 (1,7,8,8) 距平
        T->>T: + 气候态均值 × 陆地掩膜<br/>回填 80×80 全局网格
    end
    T-->>UI: finished_signal(results, group)
    UI->>UI: update_all_plots() → 6 个变量 Tab
```

**界面呈现**：`result_tabs` 为每个变量准备一个画布（海表温度 / 盐度 / 密度 / 叶绿素 / 溶解氧 / 初级生产力），`time_slider_group1/2` 分别切换两组的第 1–7 天。绘图用 cartopy 投影，纬度方向反转为 `lat = linspace(41, 37, 80)`，数据中 `0` 视作陆地显示为透明。

`save_results()` 可把 6 个变量 × 7 天的结果导出为 `.npy`。

---

### 8.1 离线批量预报 `run_forecast.py`（已实跑验证）

除了 GUI，仓库里还有一个不依赖 PyQt5 的命令行脚本，可直接用 `regions_models_DTS/` 的权重跑完整预报：

```bash
cd forecast_system
python run_forecast.py                 # 全部 65 个有效区域
python run_forecast.py --limit 5       # 试跑前 5 个区域
python run_forecast.py --regions 0_8 4_4
```

输出到 `runs/forecast_<时间戳>/`：三个变量的 `(7, 80, 80)` npy、`forecast_overview.png` 总览图、`report.json`（逐区域耗时、权重匹配情况、跳过原因）。

**实测结果**（CPU 推理，65 个区域全量）：

| 项 | 结果 |
|---|---|
| 区域 | **65 / 65 全部成功**，跳过 0 |
| 权重加载 | 每个区域 missing = 0、unexpected = 0（剥离 `Model.model.` 前缀后完全匹配） |
| 总耗时 | 82.7 s（单区域 0.28 – 2.00 s） |
| 密度 | 1019.24 – 1024.57 kg/m³，均值 1022.54 |
| 温度 | 270.72 – 293.07 K（≈ −2.4 ~ 19.9 °C），均值 281.56 |
| 盐度 | 29.40 – 31.30 PSU，均值 30.40 |
| 空间拼装校验 | 预测场零值分布与陆地掩膜 **6400 / 6400 格点完全一致** |

> 三项输出都落在真实渤海鲜值范围内，说明**权重与模型结构匹配、10×10 瓦片拼装正确**。

**运行环境注意**：
- Anaconda 环境需把 `Library\bin` 加入 `PATH`，否则 `import ssl` / numpy C 扩展会报 DLL 缺失；
- Anaconda 的 MKL 与 PyTorch 的 OpenMP 冲突时设 `KMP_DUPLICATE_LIB_OK=TRUE` 绕过。

**已知数据缺陷（重要）**：主目录 `processed_data/analysed_sst/` 文件系统损坏，SST 的输入与均值会自动回退到 `processed_data_2025.*` 备份，脚本会打印醒目警告。备份与盐度/密度的时相不一致，**该次结果仅用于验证链路，不能作为科学结论**。可用环境变量 `BOHAI_SST_DIR` 显式指向正确的 SST 目录。

---

## 9. 大模型层（Agent + RAG + function calling）

大模型不是「把数字拼进 prompt 调一次 API」，而是一个**带工具调用能力的分析助手**，代码在 [`forecast_system/llm/`](forecast_system/llm/)。

### 9.1 架构

```
用户提问
  → RAG：先检索历史误差记录，作为背景注入
  → ForecastAgent（工具调用循环，最多 5 轮）
      ├─ 模型决定调用哪个工具（function calling）
      ├─ ToolRegistry 本地执行 → 结果以 role=tool 回传
      └─ 循环直到模型给出最终文本回答
  → PyQt 面板实时展示「思考 / 工具调用 / 工具结果」
```

| 模块 | 职责 |
|---|---|
| [`config.py`](forecast_system/llm/config.py) | 多服务商配置（DeepSeek / OpenAI / Ollama / 自定义），密钥只从环境变量读取 |
| [`client.py`](forecast_system/llm/client.py) | OpenAI 兼容客户端，纯 `urllib` 实现，支持 SSE 流式、JSON 模式、function calling、指数退避重试 |
| [`tools.py`](forecast_system/llm/tools.py) | 7 个预报查询工具 + 注册表，异常统一转成 `{"error": ...}` 回传模型 |
| [`rag.py`](forecast_system/llm/rag.py) | numpy 实现的 TF-IDF 检索，知识库来自项目真实记录文件 |
| [`agent.py`](forecast_system/llm/agent.py) | 工具调用循环 + 过程事件回调 |
| [`prompts.py`](forecast_system/llm/prompts.py) | 角色设定、上下文描述、检索结果拼接 |
| [`chat_widget.py`](forecast_system/llm/chat_widget.py) | PyQt 停靠面板（多轮对话、一键解读、工具轨迹展示） |

### 9.2 工具（function calling）

模型自己决定查什么，而不是被动接收一大段数字：

| 工具 | 作用 |
|---|---|
| `list_variables` | 列出可用变量与预报时效 |
| `basin_series` | 全海域 7 天均值序列（看总体趋势） |
| `region_series` | 指定区域的 7 天序列（局地下钻） |
| `spatial_stats` | 某天的空间统计（均值/极值/标准差） |
| `top_regions` | 定位热点 / 冷点区域 |
| `compare_days` | 两个时效之间的空间变化 |
| `retrieve_cases` | 检索历史误差案例（RAG） |

**为什么用工具而不是把统计塞进 prompt**：6 变量 × 7 天 × 6400 格点无法直接喂给模型。工具化后 prompt 只有几百 token，模型可按需多轮下钻，且每个数字都能追溯到一次具体调用，便于核对。

### 9.3 RAG：知识库来自项目自身数据

知识库不是外部文档，而是项目里已有的三份真实记录：

| 来源 | 内容 |
|---|---|
| `PYQTUIv7/EvaluationRecord.txt` | 65 个区域的测试集 MAE / RMSE / MRE |
| `PYQTUIv7/OceanNum.txt` | 每个区域的海域像素数（判断瓦片代表性） |
| `PYQTUIv7/FitRecord.txt` | 每个区域的状态方程系数 a / b / c |

检索用 TF-IDF + 余弦相似度（numpy 实现，无外部依赖），中文按「单字 + 二元组」分词。这样模型在断言「某区域预报可信」之前，可以先检索到该区域的历史误差水平。

### 9.4 自测

```bash
cd forecast_system
python llm/selftest.py     # 27 项，不需要 torch / PyQt5 / 网络
```

覆盖：全部工具（含越界、未知工具、全陆地瓦片的容错）、真实记录文件的 RAG 检索、客户端请求构造与响应解析、agent 的多轮工具调用循环。

### 9.5 配置

```bash
# DeepSeek（默认）
export DEEPSEEK_API_KEY="sk-..."

# 或切换服务商
export LLM_PROVIDER=ollama          # 本地模型，无需密钥
export LLM_PROVIDER=openai
export LLM_BASE_URL=...             # 自定义 OpenAI 兼容端点
export LLM_MODEL=...
```

> **密钥管理**：早期版本把 API Key 明文硬编码在 `model_prediction_widget.py:29`。本仓库已改为从环境变量读取，请按 [§2.2](#22-环境变量) 设置。如果你曾用过旧版本，**请到 DeepSeek 控制台吊销旧密钥**。

> 旧的「现象分析」区（`AnalysisThread`）仍然保留：它做一次性摘要调用，适合快速看结论；新的 AI 面板支持多轮追问与工具下钻。两者并存。

---

## 10. 两代工程对照

| 维度 | PYQTUIv7（第一代，2024-07） | forecast_system（第二代，2025-07） |
|---|---|---|
| 预报对象 | 仅海表密度 SSD | 物理三要素 + 生化三要素（6 变量） |
| 界面框架 | `BOHAI.ui`（Qt Designer）+ `uic.loadUi` | 纯代码构建，5 个 Tab |
| 主界面文件 | [`UI.py`](PYQTUIv7/UI.py) 640 行 | [`Main_test.py`](forecast_system/Main_test.py) 4156 行 |
| 数据获取 | 离线：用户手工准备 `NC/` 目录 | 在线：内置 Copernicus 下载 Tab |
| 数据处理 | `User_Data_Process.py` 736 行 | 集成进主窗口 `数据处理` Tab |
| 预报控件 | `Network` 线程 | [`model_prediction_widget.py`](forecast_system/model_prediction_widget.py) 1282 行 |
| 结果展示 | 7 个"第 N 天"页签 + 66 行指标表 | 6 变量 Tab + 7 天滑块 + cartopy 地图 |
| 评估 | 测试集 MAE/RMSE/MRE 表 + 逐像素误差图 | 无独立评估界面 |
| LLM 分析 | 无 | ✅ Agent + RAG + function calling（7 个工具，多轮下钻） |
| 打包 | PyInstaller（`UI.spec`） | 无 |
| 模型 | `CONV3D_LSTM`（`Predict.py:319-485`） | `STF_DFN` 骨架（DTS / COP 两组） |
| 网络规模 | `Transformer(24,16,2,6,40)` | 同配置，但双组、输入通道数不同 |
| 物理融合系数 | 从 `FitRecord.txt` 读取 | `curve_fit` 运行时拟合 |

**演进关系**：两代共用"80×80 底图 → 10×10 区域切片 → 8×8 瓦片 → 逐区域建模型 → 距平预报 → 加回均值 × 掩膜"这一整套范式，第二代在此基础上（a）把数据处理从独立脚本搬进 GUI、（b）接入了在线数据下载、（c）从单要素扩展到双变量组、（d）增加了 LLM 解释层。

---

## 11. 记录文件格式

第一代工程用三份 `65 行` 的文本文件充当"轻量数据库"，三者**行序必须一致**（界面按行号取用）：

**`FitRecord.txt`** —— 物理融合系数：

```
0_8 a = 1.2163344002144574, b = -0.1473347711970061, c = -2.7735185259558648e-09 0.05000351342879077
```

| 字段 | 含义 |
|---|---|
| `parts[0]` | 区域 ID `{row}_{col}` |
| `parts[3]` / `parts[6]` / `parts[9]` | 状态方程系数 `a` / `b` / `c` |
| `parts[10]` | 第 5 列，**代码从未读取**（值域 0.01–0.37，疑似拟合优度） |

**`EvaluationRecord.txt`** —— 测试集指标：`<区域> test_loss_mae <MAE>, test_rmse <RMSE>, test_mre <MRE>`；界面在末尾追加一行 65 个区域的算术平均。

**`OceanNum.txt`** —— `<区域> <海域像素数>`（0–64），用于计算有效像素数以归一化评估指标。

---

## 12. 缺陷清单与修复状态

三份分析文档共记录 **93 项**问题（界面 37 + 模型 40 + 第一代 38）。完整清单见 [`docs/analysis/`](docs/analysis/)。下面按「已修复 / 仍存在」区分。

### ✅ 本次已修复

| # | 问题 | 修复方式 |
|---|---|---|
| 1 | **CUDA 硬编码**（`model_prediction_widget.py`、`ocean_models_*.py`、`UI.py`、`Predict.py` 共十余处 `.cuda()`） | 统一 `resolve_device()` / `get_device()` 探测；张量与模型统一 `.to(device)`；无 GPU 自动走 CPU |
| 2 | **`torch.load` 未指定 `map_location`** | 新增 `torch_load_safe()`：显式 `map_location` + `weights_only=False` 兼容旧格式，旧版本不支持该参数时自动回退 |
| 3 | **预测失败被伪装成成功** | 新增 `failed_signal`，异常与「空结果」都走失败分支；`prediction_completed` 加空结果双保险 |
| 4 | **缺失日期静默复用同一文件**（`sorted(all_files)[-1]`） | 改为显式报错并跳过该区域，记录 `failure_reason`，不再用零数组兜底 |
| 5 | **模型组下拉框重复创建**（两个 `model_group_combo`） | 移除未连接信号的那一份 |
| 6 | **`normalize_tensor` min/max 写反** | 常量按 `lo < hi` 正确排序；`fixed` 模式下两个分支真正不同（`[0,1]` / `[-1,0]`） |
| 7 | **`modify_tensor` 5 组布尔掩码 + 硬编码 `.cuda()`** | 化简为等价单行向量化实现，脱离 CUDA |
| 8 | **`calculate_trend_factors` 硬编码 `steps=20` + Python 循环** | 步长由实际时间维推导，向量化，设备跟随输入 |
| 9 | **交叉项分母无 epsilon**（`S=T=0` 产生 NaN） | 分母加 `1e-8` |
| 10 | **`aggregate_atm` 双流回连取错通道** | `fixed` 模式下第二路取 `x[:, c_in:2*c_in]` |
| 11 | **输出头 8 层线性无激活** | `fixed` 模式下层间插入 GELU（参数形状不变，state_dict 仍可互换） |
| 12 | **Transformer 缺位置编码** | 加入正弦位置编码（无参数、不改变 state_dict） |
| 13 | **均值场/掩膜不在 `state_dict` 且不随设备迁移** | 改为 `register_buffer(..., persistent=False)`：不污染权重文件，但跟随 `.to(device)` |
| 14 | **第一代工程路径不存在**（`RecordData/`、`TrainedModel/`、`PreandLoss/`） | 新增 `resolve_data_path()` 按候选顺序解析，兼容两种目录布局 |
| 15 | **`Model.load_state_dict` 静默成功** | 改为 `strict=False` 并显式报告缺失/多余键，完全失配时抛错 |

> **向后兼容设计**：模型前向有 `legacy` / `fixed` 两种模式。
> `legacy`（默认）与历史训练权重逐位一致，保证 `regions_models_DTS/` 里已有的 65 个 `.model` 仍可直接推理；
> `fixed` 才启用上述模型侧修复（激活输出头、去 ReLU、位置编码、修正归一化）。
> 由 `model_prediction_widget.MODEL_MODE` 或 `Model_DTS(region, mode=...)` 切换。
> 这样「修 bug」和「不破坏已有权重」不再冲突。

### 🔴 仍存在（阻断级）

1. **COP 模型目录在当前机器上已损坏**（`os error 1392`）：见 [§13](#13-数据与运行环境说明)。
2. **两个工程都没有训练脚本**：只有模型定义与推理，模型不可复现、不可调参。

### 🟠 仍存在（正确性）

3. **第一代评估基准不一致**：预测值已加回平均场（`Predict.py:484`），却与**去均值**的模态和比较（`UI.py:193`），MAE/RMSE 必然带系统偏差。未修改——需要确认原始训练口径后再动。
4. **单样本前向**：`squeeze()` 会把 batch 维压掉，`B > 1` 时注意力会跨样本泄漏，末端 `expand_as` 直接报错。修复需改前向结构，属于重新训练范畴。
5. **`ConvLSTMFusion(12,6)` 形状不兼容**：该模块被注释未启用，保留原状以免改变 `state_dict` 键。

### 🟡 仍存在（部署与维护）

6. **关键路径仍相对 CWD**：第一代已加候选解析，但仍未引入配置中心。
7. **中文字段命名混乱**：`dos`（海表密度）易被误读为溶解氧，同一物理量三种叫法。
8. **`UI.spec` 的 `datas=[]`**：打包未包含 `.ui` / `.txt` / `.png`，产物 3.4 GB 未裁剪。

---

## 13. 数据与运行环境说明

### 13.1 本仓库不包含数据

`.gitignore` 已排除全部数据与产物：

| 排除项 | 说明 |
|---|---|
| `*.npy` | 预处理切片与掩膜（数十万小文件） |
| `*.nc` | 原始 NetCDF |
| `*.model` | 模型权重（65 个 × 8 MB ≈ 520 MB） |
| `processed_data*/`、`UserData/`、`NC/`、`LandMaskData/` 等 | 数据目录 |
| `UI`（3.4 GB） | 第一代 PyInstaller 产物 |

要完整运行，需要自行准备数据与模型权重（见 §4–§7 的目录与命名规则）。

### 13.2 当前机器的磁盘故障（重要）

分析过程中发现承载本项目的 **`I:` 卷已被标记为脏（dirty）**，且有两个目录**目录项损坏、无法读取**：

| 路径 | 状态 | 影响 |
|---|---|---|
| `forecast_system/regions_models_COP/` | `os error 1392` 不可读 | **COP 组（叶绿素/溶解氧/初级生产力）全部无法预报** |
| `forecast_system/processed_data/analysed_sst/` | `os error 1392` 不可读 | **DTS 组因缺少 SST 输入也无法预报** |

同级的 `chl / dos / nppv / o2 / sos` 目录均正常。

**建议处理顺序**：

1. **不要再往 `I:` 盘写入**，也不要删除这两个目录（chkdsk 有机会修复目录项）；
2. 先把仍可读的文件备份到其他盘；
3. 以管理员身份运行 `chkdsk I: /f`（卷被占用时选择下次重启执行）；
4. 若 `regions_models_COP` 中的权重确实丢失，COP 组需要重新训练。

此外，损坏目录会让 `os.walk` / 递归 glob 直接抛 `OSError 1392` 使程序崩溃——这也是 `model_prediction_widget.py` 的目录扫描逻辑在当前环境下无法工作的原因之一。

---

## 附：分析文档索引

| 文档 | 内容 |
|---|---|
| [`docs/analysis/forecast_system_ui.md`](docs/analysis/forecast_system_ui.md) | 第二代界面完整控件树、5 个 Tab 逐控件职责、3 条数据流、线程模型、14 个依赖、37 项技术债 |
| [`docs/analysis/models.md`](docs/analysis/models.md) | DTS / COP 逐层张量推导、注意力数学定义、参数量手算、两组差异对比、40 项技术债 |
| [`docs/analysis/pyqtui_v7.md`](docs/analysis/pyqtui_v7.md) | 第一代工程定位、控件树、12 步数据流水线、记录文件格式、关键参数总表、38 项技术债 |

> 本 README 由对全部源码的逐行通读整理而成，所有结论均给出行号出处，可在上述分析文档中追溯。
