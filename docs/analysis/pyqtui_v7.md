# PYQTUIv7 工程分析

- 分析对象：`I:\game\PYQTUIv7`（2024 年渤海海表密度预报桌面端，PyQt5 + PyTorch）。
- 已完整通读的文件：`UI.py`（640 行）、`User_Data_Process.py`（736 行 / 39 226 B）、`Predict.py`（593 行）、`Tools.py`（133 行）、`BOHAI.ui`（750 行）、`UI.spec`（38 行）；并只读前 60 行采样 `FitRecord.txt`、`EvaluationRecord.txt`、`OceanNum.txt`（三者均为 65 行）。
- 目录事实通过"非递归"方式核对：`LandMaskData/SSDAverageData/NC` 只列顶层文件名，`UserData` 只用 `Directory.EnumerateDirectories` 流式取顶层目录名（**未做递归 glob / 未做全目录文件扫描**）。`UserData` 顶层为 **126 个目录、顶层无文件**，因此 27 万文件全部位于二级子目录中。
- 引用格式为 `文件:行号`；除本文件外未修改任何内容（只读分析）。

---

## 1. 工程定位与目录结构

### 1.1 定位

渤海（BOHAI）海域**海表密度 SSD** 的智能预报系统：输入 3 个海洋要素（SSD 密度、SST 海温、SSS 盐度），做 21 天→未来 7 天的区域化预报，界面标题即"渤海海表密度智能预报系统"（`BOHAI.ui:14`）。三个要素与 NC 变量名的映射写死在 `Feature_NC_name()`（`User_Data_Process.py:36-45`）：

| 界面/特征名 | NC 变量名 | 代码位置 |
|---|---|---|
| `SSD` | `dos` | `User_Data_Process.py:42` |
| `SST` | `analysed_sst` | `User_Data_Process.py:42` |
| `SSS` | `sos` | `User_Data_Process.py:42` |

只有 `ssd` 会额外做 VMD 分解（`User_Data_Process.py:168-171`）。

### 1.2 顶层目录（实测）

| 路径 | 类型/规模 | 含义 |
|---|---|---|
| `PYQTUIv7\LandMaskData\` | 100 个文件，`0_0.npy` … `9_9.npy` | 10×10 区域、每区 8×8 的**陆海掩膜**（海洋=1/陆地=0），切片时逐区相乘（`User_Data_Process.py:223-224`） |
| `PYQTUIv7\SSDAverageData\` | 100 个文件，`0_0.npy` … `9_9.npy` | 每区 8×8 的 **SSD 平均场（气候态）**，网络输出后加回（`Predict.py:424,484`） |
| `PYQTUIv7\NC\` | 64 个文件（60 个 `.nc` + 4 个 `.zip`） | 原始 NetCDF：`SSD/SSS/SST` × 20 个日期窗口 |
| `PYQTUIv7\UserData\` | 126 个顶层目录，二级子目录内约 27 万文件 | 全部中间/成品切片数据（`.npy`）与索引（`.txt`） |
| `PYQTUIv7\__pycache__\`、`UI`（3 437 395 336 B ≈ 3.4 GB） | — | 解释器缓存与 PyInstaller 单文件产物 |
| `FitRecord.txt` / `EvaluationRecord.txt` / `OceanNum.txt` | 6 522 / 4 289 / 448 B | 拟合系数、评估指标、海域像素数三份"数据库" |
| `PreSSD.xlsx`、`RegionDivision.png`、`DOCX 文档.docx` | — | 上次预测导出、区域划分示意图、说明文档 |
| `I:\game\forecast_system\` | 同级工程 | 后继/并行版本（`ocean_models_DTS.py` 等），本次不在范围内 |

### 1.3 `NC\` 命名规则与时间范围

命名规则：`{特征}{起始yyyymmdd}to{结束yyyymmdd}.nc`，窗口长度 **21 天**、起始日逐日滑动：

```
SSD20240121to20240210.nc      SSD20240122to20240211.nc   …   SSD20240209to20240229.nc
SSS20240121to20240210.nc      … 20 个
SST20240121to20240210.nc      … 20 个
```

- 起始日集合 = `20240121…20240131`（11 天）+ `20240201…20240209`（9 天）= **20 个起点**，覆盖 `2024-01-21 ~ 2024-02-29`。
- 另有历史压缩包 `0101to0131.zip`、`0111to0210.zip`、`2024.01.21-2024.02.20.zip`、`数据下载0131to0229.zip`。
- 与业务口径的对应：落盘标记（Sign）为 **MMDD，0121–0131 + 0201–0209 共 20 个**（见 1.4），即"按预测起始日打标"。

### 1.4 `UserData\` 命名规则（实测族名 + 代码生成规则）

`UserData` 顶层共 **33 个命名族 × 20 个 `_MMDD` 后缀 + 遗留族**，实测日期后缀恰为：

```
0121,0122,…,0131, 0201,…,0209      （20 个）
```

命名链（代码写出顺序，含行号）：

| 序号 | 目录/文件 | 代码位置 | 说明 |
|---|---|---|---|
| ① | `UserData\{feat}_BOHAI\array_{day}.npy` | `User_Data_Process.py:71-74` | NC 逐日原始场，1 基序号 |
| ② | `UserData\{feat}_BOHAI_turned\array_{n}.npy` | `:81-82`、`Tools.py:34-40` | 旋转 180°+镜像（**先翻转行再翻列**，等于上下+左右翻转） |
| ③ | `UserData\{feat}_BOHAI_turned_80\array_{n}.npy` | `:88-136` | 统一到 80×80（96/32 重采样，已是 80 则复制） |
| ④ | `UserData\{feat}_avg_array_80_{Sign}.npy` | `:147` | 全时段平均场（去均值用），**文件名带 Sign 但不放进子目录** |
| ⑤ | `UserData\{feat}_BOHAI_turned_80_det\array_{n}.npy` | `:152-164` | 去均值（减去 ④）后的异常场（"det" 被变量写作 `deta`） |
| ⑥ | `UserData\{feat}_BOHAI_turned_80_det_VMD_mode{1,2,3}\array_{n}.npy` | `:187-205` | 仅 SSD：对 ⑤ 逐像素 VMD，K=3 个模态分别落盘 |
| ⑦ | `UserData\{feat}_BOHAI_turned_80_det_sliced_8_{Sign}\{row}_{col}\{row}_{col}_{day}.npy` | `:211-231` | 非 SSD 分支：切 10×10 个 8×8 块并乘掩膜 |
| ⑦' | `UserData\{feat}_BOHAI_turned_80_det_sliced_8_VMDmode{1,2,3}_{Sign}\{row}_{col}\{row}_{col}_{day}.npy` | `:232-304` | SSD 分支：3 个模态各一份切片 |
| ⑧ | `UserData\{feat}_BOHAI_turned_80_det_sliced_8[_VMDmode{k}]_{Sign}\{row}_{col}_{FEATURE}.txt` | `:309-356` | 每个区域一个索引文件，内容是 ⑦/⑦' 的 `npy` 路径列表（每行一个） |
| ⑨ | 清理 ①、②、⑤、⑥ 与 ④ | `:362-374` | 只保留 `_turned_80`（该行被注释掉，`:365`）与切片目录 |

实测命名的两处"野生"现象（历史运行残留，可佐证 Sign 是自由文本）：

- `ssd_BOHAI_turned_80_det_sliced_8_VMDmode1_2`（Sign 直接写成 `2`，无 MMDD）；
- `ssd_BOHAI_turned_80`、`sst_BOHAI_turned_80`、`sss_BOHAI_turned_80` 仍然存在 —— 正是因为 `User_Data_Process.py:365` 的删除被注释掉。

---

## 2. 界面结构（BOHAI.ui 控件树 + UI.py 类/信号槽）

### 2.1 控件树（`BOHAI.ui`，QMainWindow，1801×877）

| 层级 | 对象名 | 类型 | 文字/参数 | 行号 |
|---|---|---|---|---|
| 0 | `MainWindow` | QMainWindow | 渤海海表密度智能预报系统 | `:4,13-15` |
| 1 | `centralwidget` | QWidget | — | `:16` |
| 2 | `DataProcess` | QPushButton | 数据预处理 | `:17-29` |
| 2 | `RunCondition` | QTextBrowser | 运行情况输出框 461×291 | `:30-39` |
| 2 | `RunCondition_label` | QLabel | 运行情况 | `:40-52` |
| 2 | `NetRun` | QPushButton | 开始预测 | `:53-65` |
| 2 | `DeleteSign` | QPushButton | 删除标记文件 | `:66-78` |
| 2 | `tableWidget` | QTableWidget | 10 行 × 2 列，只读（"已有数据"） | `:79-118,88-96` |
| 2 | `RunCondition_label_2` | QLabel | 已有数据 | `:119-131` |
| 2 | `tabWidget` | QTabWidget | 951×801 | `:132-140` |
| 3 | `tab` | QWidget | 页签"预测结果" | `:144-147` |
| 4 | `tabWidget_2` | QTabWidget | 内层 7 页 | `:148-159` |
| 5 | `tab_3`…`tab_9` | QWidget | 第一…第七天 | `:160,176,192,208,224,240,256` |
| 6 | `gridLayoutWidget`…`gridLayoutWidget_7` | QWidget | 承载图像 | `:164,180,196,212,228,244,260` |
| 6 | `gridLayout_1`…`gridLayout_7` | QGridLayout | **显示 7 天结果图** | `:173,189,205,221,237,253,269` |
| 3 | `tab_2` | QWidget | 页签"指标显示" | `:274-277` |
| 4 | `RecordTableWidget` | QTableWidget | **66 行 × 3 列** | `:278-362,287-291` |
| 2 | `TestRecord` | QPushButton | 测试集覆盖 | `:365-377` |
| 2 | `layoutWidget`(1) | QWidget | 990,50 参数区（HBox: 标签列 + 输入列） | `:378-669` |
| 3 | `epoch_label` | QLabel | NC路径（遗留命名） | `:391-407` |
| 3 | `batchsize_label` | QLabel | 特征名称（遗留命名） | `:410-426` |
| 3 | `sr_label` | QLabel | 存储标记（遗留命名） | `:429-445` |
| 3 | `D_lr_label` | QLabel | 待删除标记 | `:448-464` |
| 3 | `G_lr_label` | QLabel | 待删除特征 | `:467-483` |
| 3 | `Adam_1_label` | QLabel | 预测标记（遗留命名） | `:486-502` |
| 3 | `label` | QLabel | 预测日期 | `:505-521` |
| 3 | `NcPath` | QLineEdit | 默认 `NC/SSD20240101to20240121.nc` | `:528-550,536` |
| 3 | `FeatureName` | QComboBox | SSD / SST / SSS | `:553-581` |
| 3 | `SaveSign` | QLineEdit | 默认 `21day` | `:584-594,592` |
| 3 | `DeleteSignNeeded` | QLineEdit | 默认 `21day` | `:597-607` |
| 3 | `DeleteFeatureNeeded` | QComboBox | SSD / SST / SSS | `:610-638` |
| 3 | `PredictSign` | QLineEdit | 默认 `21day` | `:641-651` |
| 3 | `PreStartDay` | QLineEdit | 默认 `2019-04-04` | `:654-664,662` |
| 2 | `layoutWidget`(2) | QWidget | 运行进度条区 | `:670-715` |
| 3 | `label_2` / `progressBar` | QLabel / QProgressBar | 运行进度 / 绿色进度条 | `:681-712` |
| 2 | `ReadFile` | QPushButton | 浏览（选 `.nc`） | `:716-728` |
| 1 | `menubar` → `menuGAN` | QMenu | 控制器（空菜单） | `:730-745` |
| 1 | `statusbar` | QStatusBar | — | `:746` |

> 注意：**`layoutWidget` 出现两次**（`:378`、`:670`），`uic.loadUi` 会把同名属性覆盖，属于 UI 文件缺陷（见第 7 节）。

### 2.2 UI.py 的类与职责

| 类 | 基类 | 行号 | 职责 |
|---|---|---|---|
| `TaskProgress` | — | `User_Data_Process.py:20-34` | 带 `threading.Lock` 的进度计数，`update_progress()` 直接 `emit` 进度信号 |
| `NcDataProcess` | `QThread` | `UI.py:21-39` | 数据预处理入口；`Process_run()` 在 QThread 内**再起一个 `threading.Thread`** 调 `NcData_Process`（`:34-39`） |
| `DeleteSign` | `QThread` | `UI.py:42-91` | 删除标记文件/目录；`:53-86` 为实际删除逻辑，`ssd` 走 3 个 VMD 目录（`:56-71`），其他特征走 1 个（`:72-79`），再删 `{feat}_avg_array_80_{Sign}.npy`（`:81-83`） |
| `Network` | `QThread` | `UI.py:94-253` | 推理；`model_run()`（`:108-229`）逐区域组 batch 并出图；`network_run()`（`:231-253`）把起始日转成 `DayList` |
| `UI` | `QWidget` | `UI.py:256-633` | 主界面，`uic.loadUi('BOHAI.ui')`（`:277`） |

### 2.3 信号/槽（全部连接点）

| 信号 | 定义 | 发射 | 槽 | 连接 |
|---|---|---|---|---|
| `User_dataProcess_signal(str,str,str,dict)` | `UI.py:22` | `:390` | `NcDataProcess.Process_run` | `:281` |
| `NcDataProcess_receive_signal(str,dict)` | `:257` | `User_Data_Process.py:380` | `UI.NcDataProcess_show` | `:283` |
| `DeleteSign_signal(str,str,dict)` | `:43` | `:548` | `DeleteSign.Delete_run` | `:294` |
| `DeleteSign_receive_signal(list,str,dict)` | `:259` | `UI.py:86` | `UI.DeleteSign_show` | `:296` |
| `PredictSign_signal(str,dict,str)` | `:95` | `:406` | `Network.network_run` | `:287` |
| `network_receive_signal(dict×4)` | `:258` | `:229` | `UI.network_show` + `UI.PredictSave` | `:289-290` |
| `DataBarProgress_signal(int)` | `:260` | `:77,85,138,150,164,208,307,360,374,378` | `UI.ProgressShow` | `:284` |
| `PredictBarProgress_signal(int)` | `:261` | `:112,242` | `UI.ProgressShow` | `:291` |
| `DeleteBarProgress_signal(int)` | `:262` | `:57,61,65,73,80,85,89` | `UI.ProgressShow` | `:297` |

按钮槽连接：`NetRun→UI.network_run`（`:300`）、`DataProcess→NcDataProcess_run`（`:301`）、`DeleteSign→DeleteSign_run`（`:302`）、`TestRecord→DataDisWidgetUpdate`（`:303`）、`ReadFile→readFile`（`:304`）。

**线程模型**：三个 `QThread` 子类都没有重写 `run()`，即"空跑"线程，实际工作交给内部 `threading.Thread`（`UI.py:34,90,249`）；信号跨线程由 Qt 队列投递，因此能工作，但 `QThread` 在这里只当"信号宿主"用。

---

## 3. 数据处理流水线（NC → 切片 → 旋转/镜像 → VMD → 按区域/日期落盘）

主函数 `NcData_Process()`（`User_Data_Process.py:48-380`），进度分档 10/20/30/40/50/60/70/80/90/100（`:76,84,137,149,163,207,306,359,373,377`）。逐步：

| 步 | 阶段 | 关键函数 / 代码 | 输入 → 输出 | 命名规则 |
|---|---|---|---|---|
| 1 | 区域表 | `output_region_generate(0,10)`（`Tools.py:6-18`） | → `['0_0'…'9_9']` 共 100 个 | `row_col`，行列 0 基 |
| 2 | 读 NC | `nc.Dataset(input_nc,'r')`、`nc_file.variables[name][:].filled(0)`（`:62-63`） | `.nc` → `ndarray`；4 维（SSD/SSS）在 `:65-66` `squeeze(axis=1)` 去掉深度维；缺失值补 0 | `nc_folder_name = {feat小写}_BOHAI`（`:71`） |
| 3 | 逐日落盘 | `np.save(..., f'array_{i+1}.npy')`（`:73-74`） | 每天一个 npy，**1 基序号** | `array_1.npy` … |
| 4 | 旋转/镜像 | `glob_dir_to_list()`（`Tools.py:47-55`，按 `array_` 序号排序，`:43-44`）→ `turn()`（`Tools.py:34-40`） | `array_i.npy` → `_turned\array_i.npy` | `rotate_2d_array`（`Tools.py:21-26`：`array[::-1]` 后再逐行 `row[::-1]`）+ `mirror_2d_array`（`Tools.py:29-31`：逐行 `row[::-1]`）；两步叠加 = 行、列均翻转 |
| 5 | 统一 80×80 | `:88-136` | `_turned` → `_turned_80` | 实测形状分支：`shape[0]==80` 直接 `shutil.copy2`（`:91-98`）；`==96` 用 `griddata(method='nearest')` 映射到 `linspace(0,95,80)`（`:99-117`）；`==32` 同理映射 `linspace(0,31,80)`（`:118-136`）；`NaN→0`（`:114,133`） |
| 6 | 平均场 | `sum_array += array` → `/dataDayNum`（`:141-146`） | → `{feat}_avg_array_80_{Sign}.npy`（`:147`） | 用 `dataDayNum`（NC 天数）做分母 |
| 7 | 去均值 | `current_array - mean_array`（`:153-161`） | `_turned_80` → `_turned_80_det` | 变量名 `deta` 为笔误（`:152,162,206,210,...`） |
| 8 | VMD | `VMD(signal, alpha, tau, K, DC, init, tol)`（`:191`） | 仅 `feat=='ssd'`；对 80×80 每个像素的时间序列（长度 = 天数）分解 | 参数：`K=3, alpha=2000, tau=0, DC=0, init=1, tol=1e-7`（`:181-186`）；结果 `modes[k,:,l,j]`（`:187`），长度不符时用 `interp1d` 线性重采样兜底（`:193-198`） |
| 9 | 模态落盘 | `_VMD_mode{k+1}\array_{n}.npy`（`:201-205`） | → 3 个模态目录 | `mode1/mode2/mode3` |
| 10 | 切片 + 掩膜 | 双重 `for row in range(10): for col in range(10)`，`block = data[row*8:(row+1)*8, col*8:(col+1)*8] * mask`（`:220-231` 非 SSD；`:254-304` SSD 三分支） | 80×80 → 100 个 8×8 块 | 子目录 `{row}_{col}`；文件 `{row}_{col}_{index+1}.npy`（`:229`）；目录 `..._sliced_8_{Sign}` / `..._sliced_8_VMDmode{k}_{Sign}`（`:212,233-241`）；掩膜来自 `LandMaskData/{row}_{col}.npy` |
| 11 | 区域索引 | `glob.glob(path+'*/'+'*.npy')` + 按序号排序（`:319-320`），按区域名匹配父目录（`:325`） | → 每区域一个 txt | `{region}_{FEATURE}.txt`（`:327`），逐行写 npy 路径，最后一行不换行（`:331`） |
| 12 | 清理 | `delete_directory()` / `delete_npy_file()`（`:363-372`，`Tools.py:58-77`） | 删 `{feat}_BOHAI`、`_turned`、`_turned_80_det`、`avg_array_80` 与 VMD 目录；`_turned_80` 的删除被注释（`:365`） | — |

落盘示例（实测）：`UserData\ssd_BOHAI_turned_80_det_sliced_8_VMDmode1_0121\<row>_<col>\<row>_<col>_1.npy`，即**按区域（`0_0`~`9_9`）+ 按日期（`0121` 等 20 个 MMDD）** 双维度组织；SSD 还会有 `VMDmode1/2/3` 三个平行副本，SST/SSS 只有单份。

`KnownNcData_Process()`（`:382-712`）是 `NcData_Process()` 的**逐行复制版**（约 330 行重复），差异仅在 `ProgressTracker.update_progress(ProcessText)` 少了信号参数、以及最后不 `emit`（详见第 7 节）。

---

## 4. 模型与训练/评估（Predict.py）

### 4.1 Dataset 构造

| 类 | 行号 | 行数切片 | 文件名取值 | 返回 |
|---|---|---|---|---|
| `EvaluateDataset_Developer` | `Predict.py:17-103` | 5 个索引文件各取 `[0:84]`（`:25,34,40,46,52`） | `line.split()[0]` | 5 个 `FloatTensor`：`(21,8,8)` × 5 → VMD mode1/2/3 + SST + SSS（`:98-100`） |
| `EvaluateDataset_User` | `Predict.py:106-175` | 取全文件行 | `line.split()[1]`（`:116` 等） | 同上（`:170-172`） |

- 文档串写"输入要给 21+64+7-1=91 天"（`:19`），但实际只取 **84 行**（`:25`），说明训练/验证切分口径与注释不一致。
- `__getitem__` 固定读 `range(0,21)` 天（`:69,74,79,84,89` / `:146,151,156,161,166`）→ **输入张量形状 = 21 天 × 8 区域像素 × 8**。
- `EvaluateDataset_User.__len__` 返回 `len(self.data_list7)`（`:175`），而 `data_list7` 的定义整段被注释（`:56-64`）→ 一旦取 `len()` 必 `AttributeError`。

### 4.2 网络结构 `CONV3D_LSTM`（`Predict.py:319-485`）

1. **五路编码器**：`m1Encoder1/2/3`（3 个 VMD 模态，`:322-360`）+ `Encoder2`（SST，`:361-373`）+ `Encoder3`（SSS，`:374-386`），每路都是 4 层 `Conv3d` + `ReLU` + `AdaptiveAvgPool3d`，逐级把 `(1,1,21,8,8)` 压到 `(1,3,20,7,7)`→`(1,6,19,5,5)`→`(1,9,18,3,3)`（`:439-468`）。
2. **物理融合（三系数线性回归）**：`xf_i = a*x3_i + b*x2_i + c`（`:445,456,466`），系数 `a,b,c` 来自 `FitRecord.txt` 并经 `UI.initModels()` 注入（`UI.py:342-346`）。
3. **跨模态相加 + 拼接**：`x1_i = Σ x1_m{1,2,3}_i`（`:442,453,463`），`cat(x1_i, xf_i)` 后过 `Encoder4/5/6`（`:448,458,468`）。
4. **融合**：三段结果平均 `x_add = (x_cat_1+x_cat_2+x_cat_3)/3`（`:470`），压掉最后两维（`:471-472`）。
5. **Transformer 时序头**：`Transformer(24,16,2,6,40)`（`:411`）= `input_dim=24, d_model=16, num_heads=2, num_layers=6, d_ff=40`；内部 `TransformerBlock`（`:302-316`，Post-LN）、`MultiHeadAttention`（`:267-289`）、`FeedForward`（`:292-299`）；`forward` 末尾硬编码 `x.view(-1, 24*16)`（`:263`）。
6. **回归头**：`Linear 384→350→300→250→200→150→100→50→7`（`:413-422`）→ 输出 7 天标量。
7. **空间展开与反归一**：把 7 个标量 `expand_as(torch.randn(1,1,1,8,8))` 广播成 7 个 8×8（`:423,477-483`），再 `x7 = (x6 + SSDAverage) * landmask`（`:484-485`）。

### 4.3 Model 封装与训练/评估

- `Model`（`Predict.py:488-547`）：构造时把 `CONV3D_LSTM` 搬到 `.cuda()`（`:493-497`），`loss = Evaluation()`、`opt = Adam(lr=1e-4, weight_decay=1e-6)`、`scheduler = StepLR(step_size=5, gamma=0.95)`（`:498-500`）。
- `eval_network()`（`:506-527`）：`torch.no_grad()` 逐 batch 前向、把预测堆叠返回；**指标计算整段被注释**（`:519,523-525`），返回的 `total_loss1/2/3` 恒为 0（`:510,527`）。
- `load_parameters()`（`:529-543`）：手工做 `module.` 前缀剥离与形状校验，不匹配则跳过并打印，`torch.load(path)`（`:531`）未做安全反序列化限制。
- **结论：本仓库内没有训练循环**。`Predict.py` 只有 Dataset + 网络 + 评估 + 权重加载与推理；`opt/scheduler/loss` 定义后从未被调用（`:498-500` 无引用）。生成 `TrainedModel/model_{row}_{col}.model`、`PreandLoss/loss_*` 的训练脚本未随工程提供——`UI.py:116-119` 只是**读取** `PreandLoss` 目录中训练期落盘的 `loss_MAE_{row}_{col}/…npy`。
- 评估指标两套：
  - `Evaluation`（`Predict.py:178-218`）：标量指标。`Parts_Cal = shape[0]*shape[1]*(shape[2]*shape[3]-landnum)`（`:190-192`，即有效海域像素数），`MAE/MSE/RMSE/MRE` 后除以 `Parts`，`PACC = 1 - MRE`（`:210-218`）。
  - `Evaluation_Picture`（`:221-249`）：**逐像素** MAE/RMSE/MRE，供界面出图（`UI.py:198` 使用的是这一套）。
- `Tools.MAE()`（`Tools.py:121-124`）另有一份**硬编码除以 18** 的 MAE，与上述两套都不一致（`:123`，上一行注释还写着 3072）。

---

## 5. 记录文件格式说明

三份文件均为 **65 行、每行 1 条记录**，第一列是区域 ID `{row}_{col}`。65 = 100 个 10×10 区域里**含海域的 65 个**（`OceanNum.txt` 最小值为 2，其余 35 个区域全陆、不出现），与界面 `RecordTableWidget` 的 66 行（65 区域 + 1 均值行）一致（`UI.py:322-327`、`BOHAI.ui:287-288`）。

### 5.1 `FitRecord.txt`（65 行，6 522 B）

```
0_8 a = 1.2163344002144574, b = -0.1473347711970061, c = -2.7735185259558648e-09 0.05000351342879077
8_9 a = 1.2442683603329012, b = -0.16594267384708172, c = 6.751164072227311e-10 0.16150754944160517
```

| 列（按 `split()` 下标） | 含义 | 读取处 |
|---|---|---|
| `parts[0]` | 区域 ID `{row}_{col}` | `Tools.py:87` |
| `parts[3]`（去逗号） | 融合系数 **a** | `Tools.py:88` → `UI.py:342` → `Predict.py:445,456,466` |
| `parts[6]`（去逗号） | 融合系数 **b** | `Tools.py:89` |
| `parts[9]` | 融合系数 **c** | `Tools.py:90` |
| `parts[10]` | **第 5 列，代码未读取**（值域约 0.01–0.37，疑似拟合优度/残差类辅助量，需向作者确认） | — |

实测取值范围：`a ≈ 1.06–1.34`、`b ≈ -0.178 ~ -0.147`、`c ≈ ±6e-8`。读取函数 `read_FitTxt_files()`（`Tools.py:80-93`）用 `len(parts) >= 5` 做校验，实际需要 10 段。

### 5.2 `EvaluationRecord.txt`（65 行，4 289 B）

```
0_8 test_loss_mae 0.452464, test_rmse 0.723551, test_mre 0.000442
9_6 test_loss_mae 0.657386, test_rmse 0.796607, test_mre 0.000643   （示例行，见文件内同类记录）
```

| 字段 | 含义 | 读取处 |
|---|---|---|
| 第 1 列 | 区域 ID | `UI.py:563`（正则 `\b[\d._]+` 会把 `0_8` 当作第 0 个匹配） |
| `test_loss_mae` | 测试集 MAE | `UI.py:574,579`（`text_list[row][1]`） |
| `test_rmse` | 测试集 RMSE | `UI.py:575,579`（`[2]`） |
| `test_mre` | 测试集 MRE | `UI.py:576,579`（`[3]`） |
| 末尾 | 界面追加"平均值"行：65 条记录的算术均值 | `UI.py:574-576,585-594` |

`UI.py:320` 用名为 `read_EvaluationRecordTxt_files` 的函数（`Tools.py:109-118`）去读 **`FitRecord.txt`** 以填表头行名——因为两文件首列都是区域 ID，所以"歪打正着"能跑。

### 5.3 `OceanNum.txt`（65 行，448 B）

```
0_8 7
9_6 2
5_1 64
```

| 列 | 含义 | 读取处 |
|---|---|---|
| 第 1 列 | 区域 ID | `Tools.py:102` |
| 第 2 列 | 该 8×8 区域内的**海域像素数**（0–64） | `Tools.py:103`；`UI.py:103` 载入，`UI.py:115` 换算 `landnum = 64 - OceanNum` |

`landnum` 用于 `Evaluation.Parts_Cal`（`Predict.py:191`），但调用点 `UI.py:197` 已被注释 → 当前该值实际是**死代码**。

---

## 6. 关键参数汇总（含行号）

| 参数 | 值 | 位置 |
|---|---|---|
| 区域划分 | **10 × 10**，ID `0_0`…`9_9` | `Tools.py:6-18`；`User_Data_Process.py:50,220-221,258-259`；`UI.py:424,440,609` |
| 单区域切片长度 | **8 × 8**（`sliced_8`） | `User_Data_Process.py:212,224,229,233-235` |
| 切片块大小算式 | `data[row*8:(row+1)*8, col*8:(col+1)*8]` | `User_Data_Process.py:224,262,279,296` |
| 区域像素总数（用于 landnum） | **64** | `UI.py:115` |
| 统一网格 | **80 × 80** | `User_Data_Process.py:91,99,108,118,127,141,175` |
| 重采样规则 | 96→80（`linspace(0,95,80)`，nearest）/ 32→80（`linspace(0,31,80)`）/ 80 直接复制 | `User_Data_Process.py:99-117,118-136,91-98` |
| VMD 模态数 | **K = 3** | `User_Data_Process.py:181`（目录 `_VMD_mode1..3` `:202`） |
| VMD 其他参数 | `alpha=2000, tau=0, DC=0, init=1, tol=1e-7` | `User_Data_Process.py:182-186` |
| VMD 作用对象 | 仅 `ssd`（去均值后） | `User_Data_Process.py:168-171` |
| 输入时间长度 | **21 天** | `Predict.py:69,74,79,84,89`（User 版 `:146,151,156,161,166`） |
| 预测时间长度 | **7 天** | `Predict.py:421`（`Linear→7`）、`UI.py:246`（`StartDay..StartDay+6`）、`UI.py:415,464`（出图 7 天）、`BOHAI.ui:160-271`（7 个 tab） |
| 数据窗口/训练校验长度 | 索引取 `[0:84]`（注释称 91 天） | `Predict.py:25,34,40,46,52` |
| 日期锚点 | `2019-04-04`（起始日 → `DayList` 偏移） | `UI.py:245`；界面默认值 `BOHAI.ui:662`；`Predict.py:574-576` 的 `a,b,c` 常量正是 `FitRecord` 中 `8_9` 行 |
| 落盘日期标记 | `0121`–`0131` + `0201`–`0209`，**共 20 个 MMDD**（`_MMDD` 后缀，实测） | 生成处 `User_Data_Process.py:212,313,335-337`（Sign 来自界面 `SaveSign`，默认 `21day`，`BOHAI.ui:592`） |
| NC 数据时间范围 | 起点 `20240121`–`20240209`，窗口 21 天（`…to20240210` … `…to20240229`） | `NC\` 实测；解释性默认值 `BOHAI.ui:536` |
| 迭代/学习率 | `Adam(lr=0.0001, weight_decay=1e-6)`；`StepLR(step_size=5, gamma=0.95)` | `Predict.py:499-500` |
| Transformer 超参 | `d_model=16, heads=2, layers=6, d_ff=40, input_dim=24` | `Predict.py:411`；`view(-1,384)` `:263` |
| 测试集区域数 | **65**（界面 66 行 = 65 区域 + 平均值） | `UI.py:322-327`；`BOHAI.ui:287-288` |
| 进度条分档 | 10/20/30/40/50/60/70/80/90/100 | `User_Data_Process.py:76,84,137,149,163,207,306,359,373,377` |
| 预测进度步长 | `add_value = 93 / len(ModelsDict)`，出图阶段 93→100 | `UI.py:248,463-464,533-534,539` |
| 绘图阈值 | 预测值 `< 1000` 置 0（注释写 400） | `UI.py:608` |
| 导出文件 | `PreSSD.xlsx`，sheet `day1`…`day7` | `UI.py:600,612` |
| 索引 txt 内每行内容 | 一个切片 npy 的完整路径 | `User_Data_Process.py:329-331` |
| 打包产物名 | `UI`（onefile，`console=False`，`upx=True`，`datas=[]`） | `UI.spec:19-38,8,25,29,32` |

---

## 7. 问题与技术债（带行号）

### A. 阻断级（当前目录直接运行会失败）

1. **相对路径与实际目录不一致**：代码读 `RecordData/LandMaskData`（`UI.py:339`）、`RecordData/SSDAverageData`（`UI.py:341`）、`RecordData/RegionDivision.png`（`UI.py:511`）、`PreandLoss/loss_MAE_*`（`UI.py:116-119`）、`TrainedModel/model_*_*.model`（`UI.py:333`），但实测这些目录**均不存在**（`Test-Path` 全为 False），掩膜/平均场实际在顶层 `LandMaskData/`、`SSDAverageData/`，区域图在顶层 `RegionDivision.png`。运行时仅能靠改工作目录或补目录勉强对齐。
2. **模型与训练期产物缺失**：`TrainedModel/`、`PreandLoss/` 不在包内，`initModels()`（`UI.py:330-350`）与 `Network.model_run()`（`UI.py:116-151`）必然报错；训练脚本未随工程提供（第 4.3 节）。
3. **CUDA 硬编码**：`torch.FloatTensor(...).cuda()`（`UI.py:187-191`）、`Model.__init__` 内 `.cuda()`（`Predict.py:497`）与 `self.device` 的 CPU 回退逻辑（`Predict.py:492,515`）自相矛盾，无 GPU 机器无法启动推理。
4. **`KnownNcData_Process` 参数不匹配**：该函数多处调用 `ProgressTracker.update_progress(ProcessText)`（`User_Data_Process.py:411,419,498,542,641,694,708,712`），但 `TaskProgress.update_progress` 需要两个参数（`User_Data_Process.py:25`）→ `TypeError`；该函数一旦被调用即崩。
5. **PyInstaller 未打包任何资源**：`UI.spec:8 datas=[]`，而运行时依赖 `BOHAI.ui`（`UI.py:277`）、`FitRecord.txt`（`UI.py:320,332`）、`EvaluationRecord.txt`（`UI.py:561`）、`OceanNum.txt`（`UI.py:103`）、`RegionDivision.png`（`UI.py:511`）与 `RecordData/`、`TrainedModel/`；`console=False`（`UI.spec:32`）又吞掉异常输出。打包产物 `UI` 达 3.4 GB，明显缺少裁剪（`UI.spec:1-38` 无 `excludes`）。

### B. 逻辑正确性

6. **评估基准与被预测量不一致**：`y_pre` 已加回平均场并乘掩膜（`Predict.py:484-485`），而 `SSDtest = VMDmode1[:, :7] + VMDmode2[:, :7] + VMDmode3[:, :7]`（`UI.py:193`）是**去均值**的模态和；`Evaluation_picture(y_pre, SSDtest)`（`UI.py:198`）拿两者比，MAE/RMSE/MRE 图必然带上平均场的系统偏差。该行还标注 `TODO:测试用，待删除`。
7. **标量评估被注释、`landnum` 成死代码**：`UI.py:197` 注释掉了 `Evaluation(...)`，而 `landnum`（`UI.py:115`）只服务于这一行；界面显示的 MAE/RMSE/MRE 实际来自训练期落盘的 `PreandLoss` 文件（`UI.py:123-142`），与当场预测无关。
8. **`EvaluateDataset_User.__len__` 引用不存在的属性** `self.data_list7`（`Predict.py:175`，定义在 `:56-64` 被注释）→ `AttributeError`。
9. **`eval_network` 返回恒 0 指标**：`total_loss*` 的累加被注释（`Predict.py:523-525`），却仍 `return total_loss1/num, ...`（`:527`）；若 `test_dl` 为空还会 `ZeroDivisionError`。
10. **`Predict.py:19` 注释"21+64+7-1=91 天"与实现 `[0:84]` 不符**（`:25,34,40,46,52`）——训练/验证切分口径无法从代码自证。
11. **阈值注释与实现不符**：`UI.py:608` `pre[pre < 1000] = 0` 注释写"小于400的置为0"；且该行**原地修改**传入张量，会污染 `PredictSave` 之外仍被引用的数组。
12. **`UI.py:320` 读错文件**：`RecordTXT = read_EvaluationRecordTxt_files('FitRecord.txt')`，函数名与实参不一致（两文件恰好同构才没出错）。
13. **`YPre` 判定分支可疑**：`UI.py:438-443` 中 `if len(PREDict[key]) == 0 and len(YPreDict[key]) != 0` 才填值，否则 `YPre[day] = False`，一旦某区域有模型预测就整日退回"四联图"，与注释意图（`UI.py:477-489`）相反，实际出图分支难以预测。
14. **`FitRecord.txt` 第 5 列从未被读取**（`Tools.py:88-90` 只取 3、6、9 段），列含义无文档。
15. **`Tools.MAE()` 魔法除数 18**（`Tools.py:123`，被注释的上一行是 3072）与 `Evaluation`（`Predict.py:212`）的口径不同，属重复实现。
16. **`OceanNum`/`FitRecord`/`EvaluationRecord` 三表必须行序一致**：界面行名直接按行号取（`UI.py:322-327`），任一表缺行即错位；且 65 这个数字被硬编码（`UI.py:322`，`BOHAI.ui:288`）。

### C. 结构 / 可维护性

17. **循环导入 + 重复实例化**：`UI.py:12` 导入 `User_Data_Process`，`User_Data_Process.py:14` 又 `from UI import UI`。以 `python UI.py` 运行时主模块名为 `__main__`，`from UI import UI` 会**把 UI.py 作为第二个模块再执行一遍**，造成同名类/信号对象重复、状态分裂。
18. **`from X import *`**：`UI.py:12-14` 三处星号导入，命名空间来源不可追踪（`sleep` 之类内置名也被间接暴露）。
19. **大规模复制粘贴**：`NcData_Process`（`User_Data_Process.py:48-380`）与 `KnownNcData_Process`（`:382-712`）约 330 行重复；切片段落中 SSD 的 3 个模态分支又各复制一遍（`:254-304`），共 4 份近乎相同的循环。
20. **`QThread` 用法反模式**：三个 `QThread` 子类都未重写 `run()`，只作信号宿主（`UI.py:21,42,94`；`start()` 于 `:282,288,295`），真正干活的是内层 `threading.Thread`（`:34,90,249`），线程生命周期、取消、异常均无管理。
21. **无异常处理与日志**：整包无 `try/except`（`User_Data_Process.py:62` 直接 `nc.Dataset`）、无 `logging`，全部用 `print`；后台线程抛错只会静默终止并留下半成品目录。
22. **TODO/占位残留**：`User_Data_Process.py:16-18,56,59,75,194,409,528`；`print('弹窗')` 的告警从未实现（`:60,394`），特征名不在字典中也只是打印 `NOT IN`（`:44,59`）。
23. **变量命名混乱**：`deta`（去均值/差分）在目录名与变量名中混用（`:152,162,173,206,210`）；界面槽函数重名 `network_run`（`UI.py:231` 与 `:400`，分属不同类）；标签名 `epoch_label/batchsize_label/sr_label/Adam_1_label`（`BOHAI.ui:391,410,429,486`）与实际含义（NC路径/特征名称/存储标记/预测标记）完全无关。
24. **UI 文件重名控件**：`layoutWidget` 在 `BOHAI.ui:378` 与 `:670` 重复定义，`uic` 生成的属性会互相覆盖。
25. **死代码**：`Tools.py:127-133`；`Predict.py:56-64,92-96,544-548`；`UI.py:205-226,465-467,565-573,583-584,591`；`UI.py:119,155-162` 区域的注释掉的绘图代码。
26. **界面与业务强耦合**：`UI.py:315-319` 直接给表格塞死列名；`UI.py:413` 写死 `[True]*7`；`UI.py:246` 写死 7 天窗口。
27. **时间锚点硬编码 `2019-04-04`**（`UI.py:245`、`BOHAI.ui:662`）与 2024 年数据不匹配，默认值无法直接使用。
28. **`README`/`requirements` 缺失**：依赖 `netCDF4 / vmdpy / scipy / xlsxwriter / torch / PyQt5`（`User_Data_Process.py:4,10-13`；`UI.py:4-16`）无版本清单，且 `vmdpy` 属小众包。

### D. 性能与数据管理

29. **VMD 逐像素循环**：80×80 = **6 400 次** `VMD()` 调用（`User_Data_Process.py:188-191`），单线程、无分块/并行，是整条流水线最慢环节；长度异常时静默插值兜底（`:193-198`），掩盖了模态长度不一致的根因。
30. **重复读写与无缓存**：`_turned_80` 被反复 `np.load` 逐文件求和（`:142-145`）、去均值时再全量读一遍（`:155-161`）；已存在数据不判重、每次都重建（`User_Data_Process.py:75` 自问"是否考虑已存在数据时不重新制作"）。
31. **中间目录删除过猛**：处理末尾无条件 `shutil.rmtree`（`:363-372`，`Tools.py:58-67`），无二次确认、无回收站、无 dry-run；`_turned_80` 是否保留取决于一行注释（`:365`）。
32. **27 万小文件**：`UserData` 单区域单天的 npy 粒度（`{row}_{col}_{day}.npy`）导致文件数巨大，NTFS 下枚举/删除极慢；本次连顶层目录枚举都需规避递归扫描。
33. **Sign 自由文本且无清理策略**：Sign 直接拼进目录名（`:212,313,335`），历史残留如 `..._VMDmode1_2`（实测）与 33 个命名族混杂；删除功能（`UI.py:58-83`）只覆盖 `ssd` 的 3 个 VMD 目录和其他特征 1 个目录，另有 `_turned_80`、`_turned_80_det_VMD_*` 残余无法通过界面清理。
34. **预测导出每次覆盖** `PreSSD.xlsx`（`UI.py:600`），无时间戳；全量 `to_excel` 7 个 sheet（`:601-612`）。
35. **多进程/多区域串行**：`model_run` 逐区域串行前向（`UI.py:110-194`），65 个区域 × 每天 1 次前向，无批处理合并（注释里也标"7个8*8"，`UI.py:137,142,147`）。

### E. 打包与交付

36. `UI.spec` 仅 `Analysis(['UI.py'])`（`:5`）、无 `hiddenimports`（`:9`）：`vmdpy`、`netCDF4`、`matplotlib.backends.backend_qt5agg` 等极可能漏包；`datas=[]`（`:8`）导致第 5 条问题；`name='UI'`（`:25`）与输出文件 `I:\game\PYQTUIv7\UI`（3.4 GB，实测）一致，但无版本号/图标/签名（`:35-37` 均为 None）。
37. `matplotlib.use('Agg')` 在 `backend_qt5agg` 导入之后才调用（`UI.py:10,18`），且仍用 `FigureCanvas` 嵌入 Qt（`:487,531`），后端混用；出图函数每次新建 `plt.subplots`（`:480,491`）而不复用画布。
38. `UI.py:468-470` 用 `takeAt(0)` 清空布局却未 `deleteLater()` 旧画布（对应注释在 `:465-467` 被废弃），反复预测会持续泄漏 widget/Figure。

---

### 附：核对方式说明

- 目录事实来自：`Get-ChildItem -LiteralPath I:\game\PYQTUIv7`（顶层，非递归）、`[System.IO.Directory]::GetFiles()`（`LandMaskData/SSDAverageData/NC`，各 100/100/64 个文件）、`[System.IO.Directory]::EnumerateDirectories('...\UserData')` 流式取顶层目录名（126 个，取 15 个样本 + 全量前缀统计）。
- 未对 `I:\game\PYQTUIv7\UserData` 做递归遍历，未对该目录内约 27 万个文件做任何 glob 或内容扫描；三份记录文件按任务要求只读前 60 行（另补读末尾 5 行以确认总行数 65）。
