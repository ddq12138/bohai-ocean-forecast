# forecast_system 界面与业务层分析

> 分析对象（全文逐行通读，均读到文件末尾）：
> - `I:\game\forecast_system\Main_test.py` —— 4156 行，主窗口 `MarineApp`
> - `I:\game\forecast_system\model_prediction_widget.py` —— 1282 行，预报控件 `ModelPredictionWidget`
>
> 对比参考（仅读开头 50 行）：`Main_original.py`（4108 行）、`model_prediction_widget_original.py`（1282 行）。
> 两者与 `*_test.py` 版本开头完全一致，属于同一份代码的旧副本，**同样包含明文 API Key 与相同相对路径**（`model_prediction_widget_original.py:29`、`:20-21`）。
>
> 未读文件说明：受 I: 盘文件系统损坏影响，`forecast_system\regions_models_COP` 与 `forecast_system\processed_data\analysed_sst` 两个目录不可读，未做任何目录扫描；`ocean_models_DTS.py`、`ocean_models_COP.py`（模型结构定义）未在本次范围内通读，仅从调用侧记录。
>
> 下文行号引用格式：`Main_test.py:123` 表示 `forecast_system\Main_test.py` 第 123 行；`widget:123` 表示 `forecast_system\model_prediction_widget.py` 第 123 行。

---

## 1. 程序入口与顶层结构

### 1.1 模块级结构（`Main_test.py`）

| 区段 | 行号 | 内容 |
|---|---|---|
| 依赖导入 | `Main_test.py:1-23` | os/sys/shutil/numpy/xarray/matplotlib/scipy/cartopy/PyQt5/vmdpy；`from model_prediction_widget import ModelPredictionWidget`（`:23`） |
| 负号修复 | `Main_test.py:25` | `plt.rcParams['axes.unicode_minus'] = False` |
| 可选依赖探测 | `Main_test.py:27-34` | `import copernicusmarine` → 成功置 `CMAvailable=True`（`:31`），失败 `CMAvailable=False`（`:34`），失败仅打印 |
| 样式表 | `Main_test.py:3632-3897` | 全局 `ocean_style` QSS（深蓝海洋主题，22 个区块） |
| 入口 | `Main_test.py:3901-3944` | `if __name__ == "__main__"` |
| 死代码 | `Main_test.py:3947-4156` | 整段被注释掉的旧 `ocean_style` 与两个旧 `main()` 入口 |

### 1.2 类清单

| 类 | 基类 | 行号 | 职责 |
|---|---|---|---|
| `CredentialsDialog` | QDialog | `Main_test.py:37-114` | Copernicus 账号/密码输入，`get_credentials()` `:108`，`remember_credentials()` `:112` |
| `MarineMapCanvas` | FigureCanvasQTAgg | `Main_test.py:117-438` | 空间图/时间序列图绘制 |
| `DatasetManager` | object | `Main_test.py:441-499` | 内存中数据集容器（`{name: (Dataset, metadata)}`，`:443`） |
| `DownloadWorker` | QThread | `Main_test.py:503-648` | Copernicus 下载线程 |
| `MarineApp` | QMainWindow | `Main_test.py:651-3630` | 主窗口 |
| `ModelPredictionWidget` | QWidget | `widget:15-695` | 「模型预测」Tab 全部 UI 与交互 |
| `PredictionThread` | QThread | `widget:698-1053` | 全区域 7 天预测 |
| `AnalysisThread` | QThread | `widget:1056-1282` | 组装摘要 → 调 LLM 生成现象解释 |

### 1.3 窗口层级树（标行号）

```
QApplication (Main_test.py:3902)
 └─ MarineApp(QMainWindow)                                  Main_test.py:651
    ├─ menuBar()                                            :820
    │  ├─ 文件 → 新建 / 打开项目 / 保存项目 / 退出          :823-841  (槽实现为空 pass: :3612-3622)
    │  ├─ 视图 → 数据集面板(可勾选)                          :845-848  → toggle_dataset_panel :856
    │  └─ 帮助 → 关于                                        :851-854  → show_about :3624
    ├─ QWidget centralWidget                                :789-790 / :817
    │  └─ QVBoxLayout
    │     └─ QTabWidget  self.tab_widget                    :793-794
    │        ├─ [0] "数据下载"  QWidget                     create_download_tab :1056-1198
    │        │  ├─ QLabel 标题 "海洋数据下载"                :1062-1065
    │        │  ├─ QGroupBox "数据源设置"  QGridLayout        :1068-1069
    │        │  │  ├─ QComboBox dataset_combo               :1073-1082
    │        │  │  ├─ QHBoxLayout: start_date_edit / end_date_edit   :1086-1094
    │        │  │  └─ QGridLayout region_layout:
    │        │  │     min_lon_input :1100 / max_lon_input :1106
    │        │  │     min_lat_input :1113 / max_lat_input :1119
    │        │  ├─ QGroupBox "选择变量"  QVBoxLayout          :1129-1130
    │        │  │  ├─ QTreeView var_tree + QStandardItemModel var_model  :1133-1136
    │        │  │  └─ QHBoxLayout: select_all_btn :1141 / clear_all_btn :1145
    │        │  ├─ QGroupBox "输出设置"  QGridLayout          :1153-1154
    │        │  │  ├─ QLineEdit output_dir_edit :1157 / QPushButton browse_btn :1158
    │        │  │  └─ QLineEdit filename_edit :1165
    │        │  ├─ QHBoxLayout: download_btn :1174 / cancel_download_btn :1179
    │        │  └─ QTextEdit log_view "日志"                  :1190-1193
    │        │
    │        ├─ [1] "监测分析"  QWidget                     create_monitor_tab :1515-1650
    │        │  ├─ QLabel 标题 "海洋数据监测与分析"           :1521-1524
    │        │  └─ QSplitter(Qt.Vertical) sizes=[200,600]    :1527 / :1647
    │        │     ├─ QWidget control_panel  QGridLayout     :1530-1531
    │        │     │  ├─ dataset_combo_monitor               :1535
    │        │     │  ├─ load_data_btn ("加载数据")           :1539
    │        │     │  ├─ var_combo (editable+QCompleter)     :1545-1554
    │        │     │  ├─ time_slider(QSlider) + time_label   :1558-1566
    │        │     │  ├─ lon_input :1571 / lat_input :1579
    │        │     │  ├─ spatial_view_btn :1593 / timeseries_view_btn :1598
    │        │     │  └─ QGroupBox "实时监测"  QGridLayout    :1608-1609
    │        │     │     ├─ realtime_checkbox                :1612
    │        │     │     ├─ start_realtime_btn :1617 / stop_realtime_btn :1618
    │        │     │     ├─ realtime_status QLabel           :1625
    │        │     │     └─ refresh_btn ("刷新视图")          :1629
    │        │     └─ MarineMapCanvas  self.map_canvas        :1645
    │        │
    │        ├─ [2] "数据处理"  QWidget                     create_processing_tab :2254-2315
    │        │  ├─ QLabel 标题 "海洋数据处理"                 :2260-2263
    │        │  ├─ QGroupBox "处理设置"  QGridLayout          :2266-2267
    │        │  │  ├─ QScrollArea → scroll_content → scroll_layout :2270-2280
    │        │  │  ├─ add_var_btn "添加变量"                  :2283
    │        │  │  ├─ remove_var_btn "移除最后一个变量"        :2288
    │        │  │  └─ process_btn "执行处理"                  :2293
    │        │  └─ QGroupBox "处理进程" → QTextEdit process_log :2301-2307
    │        │
    │        ├─ [3] "模型预测"  ModelPredictionWidget        Main_test.py:801-802
    │        │  ├─ QGroupBox "数据选择"  QHBoxLayout          widget:36-37
    │        │  │  ├─ QComboBox model_group_combo ×2 ⚠        widget:41-43 / :56-59
    │        │  │  ├─ QLabel dates_label                      widget:46
    │        │  │  └─ QLabel region_label                     widget:51
    │        │  ├─ QGroupBox "模型操作"  QHBoxLayout          widget:64-65
    │        │  │  ├─ refresh_btn :68 / predict_btn :72 / save_btn :76
    │        │  │  └─ QLabel progress_label                   widget:80
    │        │  ├─ QGroupBox "时间控制"  QGridLayout          widget:86-87
    │        │  │  ├─ time_slider_group1(1..7) :91 + time_label_group1 :99
    │        │  │  └─ time_slider_group2(1..7) :104 + time_label_group2 :112
    │        │  ├─ QGroupBox "现象分析"  QVBoxLayout          widget:124-125
    │        │  │  ├─ analysis_group_combo     widget:130-136
    │        │  │  ├─ question_input QLineEdit widget:140
    │        │  │  ├─ analyze_btn              widget:145
    │        │  │  └─ analysis_result QTextEdit widget:150-153
    │        │  └─ QTabWidget result_tabs                    widget:116
    │        │     └─ 6 个 FigureCanvas Tab（初始化于 init_result_tabs）widget:184-209
    │        │        Sea Surface Temperature / Sea Surface Salinity /
    │        │        Sea Surface Density / Chlorophyll /
    │        │        Dissolved Oxygen / Primary Productivity   widget:186-193
    │        │
    │        └─ [4] "帮助"  QWidget                         create_help_tab :3291-3610
    │           └─ QLabel 标题 + 内嵌 QTabWidget help_tabs   :3300-3310
    │              ├─ "快速入门" QScrollArea                  :3313-3411
    │              ├─ "数据来源" QScrollArea（按 DATASETS 生成）:3414-3558
    │              └─ "关于" QWidget                          :3561-3607
    │
    ├─ QDockWidget "数据集"  self.dataset_dock（默认 Qt.LeftDockWidgetArea）
    │     create_dataset_dock :862-900，addDockWidget :900
    │     ├─ QListWidget dataset_list "已加载的数据集"        :871-875
    │     ├─ QPushButton delete_dataset_btn "删除选中数据集"   :879-884
    │     ├─ QListWidget variable_list "数据集中的变量"        :887-891
    │     └─ QTextEdit metadata_view "元数据"                  :894-897
    │
    └─ QStatusBar  self.status_bar                            :809-815
       ├─ QProgressBar progress_bar（宽 300，初始隐藏）        :810-813
       └─ QLabel status_label "准备就绪"                       :814-815
```

### 1.4 初始化时序（`MarineApp.__init__` `Main_test.py:746-776` → `init_ui` `:784-817`）

1. `DatasetManager()` `:748`、`current_view="spatial"` `:750`、`output_dir="processed_data"` `:759`
2. 实时监测定时器 `QTimer` 创建并首次 `connect` `:762-763`；`realtime_data=None` `:764`、`realtime_active=False` `:765`
3. 凭据字段置空 `:769-771`
4. `init_ui()` `:773`
   - `init_menubar()` `:786`
   - 建 `tab_widget` `:793`
   - 依次建 5 个 Tab：`:797` `:798` `:799` → 模型预测 `:801-802` → 帮助 `:803`
   - `create_dataset_dock()` `:806` ← **在 Tab 建完之后**，因此 Tab 构造函数中不能依赖 `dataset_list`
   - 状态栏 `:809-815`
5. 窗口标题/尺寸/图标 `:774-776`（`resize(1400, 900)`），图标由 `create_app_icon()` `:778-782` 动态纯蓝 64×64 生成

入口函数 `:3906` 之后还给控件补 `setObjectName`（`:3909-3913`）以及遍历所有 `QComboBox` 设置弹窗样式（`:3929-3941`）。

---

## 2. 各功能模块职责

### 2.1 Tab「数据下载」（`Main_test.py:1056-1198`）

- 数据源来自类常量 `MarineApp.DATASETS`（`Main_test.py:652-741`），6 个产品：

| 名称 | dataset_id | 核心变量 | 行号 |
|---|---|---|---|
| 海表温度（2008-2025） | `METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2` | `analysed_sst` | `:654-665` |
| 海表盐度/密度(1993-2023) | `cmems_obs-mob_glo_phy-sss_my_multi_P1D` | `sos`,`dos` | `:668-681` |
| 海表盐度/密度（2024-2025） | `cmems_obs-mob_glo_phy-sss_nrt_multi_P1D` | `sos`,`dos` | `:684-697` |
| 生物地球化学预报（1993-2022） | `cmems_mod_glo_bgc_my_0.25deg_P1D-m` | `chl`,`o2`,`nppv` | `:700-714` |
| 生物地球化学预报-1（2022-2025） | `cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m` | `chl` | `:717-727` |
| 生物地球化学预报-2（2022-2025） | `cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m` | `o2`,`nppv` | `:730-740` |

- 每个产品的 `time_range` 在**类定义时**用 `QDate.currentDate().addDays(-21/-1)` 求值（`Main_test.py:663` 等 6 处），即"最近 21 天"。
- 变量树：`update_download_options()` `:1235-1285`，按"核心变量 / 其他变量"两组写入 `QStandardItemModel`，核心变量默认勾选（`:1266`），其他默认不勾（`:1281`）。
- 下载流程：`start_download()` `:1301-1399`
  - `CMAvailable` 守卫 `:1303-1307`
  - 收集勾选变量 `:1317-1330`；时间/区域校验 `:1337-1352`
  - 输出目录回退 `os.path.expanduser("~")` `:1355-1357`
  - 文件名模板取自 `filename_edit` `:1360-1362`，默认 `{dataset}_{variables}_{start_date}_{end_date}.nc` `:1165`
  - 构造 `DownloadWorker` `:1365-1372` → 连 3 个信号 `:1375-1377` → `initiate_download()` `:1401-1410`
- 下载完成：`download_completed()` `:1467-1508`，基名超 30 字符截断为 `xxx...` `:1479-1482`，重名加 `_1/_2` 后缀 `:1486-1490`，随后 `DatasetManager.add_dataset` `:1493` → 刷新 Dock 列表 `:1501`；失败分支按关键词给中文诊断弹窗 `:1452-1465`。

### 2.2 Tab「监测分析」（`Main_test.py:1515-1650`）

| 功能 | 实现 |
|---|---|
| 数据集下拉 | `update_dataset_combo()` `:1904-1923`；切数据集 `dataset_selected()` `:1925-1964` |
| 变量下拉（含"变量名: 描述"） | `dataset_selected` 内填充 `:1953-1955`；选择回调 `var_selected()` `:1984-1994`；手输回调 `var_text_changed()` `:1996-2014` |
| 时间步滑块 | `update_time_controls()` `:1966-1982`（`maximum=len(time)-1`）；`time_changed()` `:2016-2022` |
| 位置定位 | `lon_input/lat_input` → `location_changed()` `:2024-2029`（**只更新画布质心点，不重绘**，注释见 `:2026`） |
| 双视图切换 | `switch_to_spatial_view()` `:2085-2091` / `switch_to_timeseries_view()` `:2093-2099`，均调 `refresh_visualization()` `:1658-1689` |
| 空间图绘制 | `MarineMapCanvas.plot_spatial()` `:126-299`（渤海范围 `set_extent([117.5,121.5,37,41])` `:136`，pcolormesh + colorbar `:230-240`，选中点标注 `:249-287`，版权角标 `:293-296`） |
| 时间序列绘制 | `plot_timeseries()` `:301-418`（点选取 `sel(method='nearest')` `:351`/`:359`，实时点叠加 `:383-394`，末点高亮 `:397-400`） |
| 实时监测 | `realtime_checkbox` `:1612` → `toggle_realtime_controls()` `:1691-1710`；`start_realtime_monitoring()` `:1712-1740`；`stop_realtime_monitoring()` `:1742-1752`；定时回调 `update_realtime_view()` `:1754-1771`；数据反演 `update_realtime_data()` `:1773-1861`；两套视图更新 `:1863-1874` / `:1876-1902` |
| 刷新 | `refresh_visualization()` `:1658-1689`（按实时/历史、空间/时序四象限分派） |
| 从文件加载 | `load_dataset_from_file()` `:2101-2154`（多选 `.nc/.nc4`） |

`MarineMapCanvas` 辅助：`get_variable_name()` `:420-427`（经 `dataset.attrs['source']` 反查 DATASETS 中文名）、`get_variable_unit()` `:429-434`、`set_current_point()` `:436-438`。

### 2.3 Dock「数据集」（`Main_test.py:862-903`）

| 控件 | 行为 |
|---|---|
| `dataset_list` | `dataset_selected_from_list()` `:980-1024`：刷新变量列表 `:994-1008`、刷新元数据文本 `:1011-1021`、联动监测页下拉 `:1024` |
| `variable_list` | `variable_selected_from_list()` `:1026-1054`：按 `current_view` 直接重绘 |
| `delete_dataset_btn` | `delete_selected_dataset()` `:905-954`：二次确认 `:914-920` → `DatasetManager.remove_dataset` `:926` → 清空画布 `:940-941` |
| 列表刷新 | `update_dataset_list()` `:956-978`（含图标、删除按钮可用性 `:972`、默认选中第一个 `:975-978`） |
| 显示/隐藏 | `toggle_dataset_panel()` `:856-860`（视图菜单） |

> 注：`:2156-2252` 的 `update_data_management_list` / `show_selected_metadata` / `remove_selected_datasets` / `export_selected_datasets` 是一套**旧版数据管理页**的残留，依赖从未创建的 `self.data_list` / `self.data_metadata_view`（详见 §7）。

### 2.4 Tab「数据处理」（`Main_test.py:2254-3189`）

界面部分（`:2254-2315`）：

| 控件 | 行号 | 行为 |
|---|---|---|
| `add_var_btn` | `:2283` | `add_variable_selector()` `:2317-2366`：动态加一行 QFrame（数据集下拉 + 变量下拉 + 时间信息标签） |
| `remove_var_btn` | `:2288` | `remove_last_variable()` `:2368-2383`（删空后自动补一个 `:2377-2379`） |
| `process_btn` | `:2293` | `execute_processing()` `:2432-2580` |
| `process_log` | `:2304` | 全过程日志（同时充当进度显示） |

`populate_dataset_combo()` `:2385-2398` 只列出 `time` 维 ≥21 天的数据集（`:2392`），否则显示"无符合要求的数据集"并禁用（`:2397-2398`）。

业务方法按步骤划分：

| 方法 | 行号 | 职责 |
|---|---|---|
| `execute_processing` | `:2432-2580` | 总编排 / 已处理跳过判断 `:2476-2480` / 汇总 `:2563-2580` |
| `preprocess_variable` | `:2582-2645` | NaN→0 `:2588-2591`，4D 取表层 `:2600-2616`，2D 升维 `:2627-2632` |
| `save_preprocessed_data` | `:2647-2674` | 按天存 `day_%03d.npy` `:2664` |
| `flip_array` | `:2676-2686` | 上下翻转（左右镜像被注释 `:2683-2684`） |
| `get_day_number` | `:2688-2695` | 文件名解析天数 |
| `flip_data` | `:2697-2753` | 步骤2，最后删除临时目录 `:2746-2750` |
| `interpolate_data` | `:2755-2880` | 步骤3，插值到 80×80 |
| `apply_land_mask` | `:2882-2955` | 步骤3.5（已是 80×80 时走这里） |
| `compute_deta_data` | `:2957-3020` | 步骤4，减均值 |
| `slice_data` | `:3047-3106` | 步骤5，切 10×10 个 8×8 块 |
| `slice_mean_data` | `:3108-3145` | 均值切成 `<i>_<j>.npy` |
| `slice_land_mask_data` | `:3147-3184` | 陆地掩膜切成 `<i>_<j>.npy` |
| `perform_vmd_decomposition` | `:3186-3289` | dos 变量 VMD 3 模态分解 |
| `get_mask_file_path` | `:3022-3026` | 固定返回 `land_mask/land0ocean1_min.npy` |
| `get_mean_file_path` | `:3028-3044` | `mean_data/<var>_avg_array_80_min.npy`，回退 `<var>_avg_array.npy` |

### 2.5 Tab「模型预测」（`model_prediction_widget.py`）

| 子组 | 控件/方法 | 行号 | 职责 |
|---|---|---|---|
| 数据选择 | `model_group_combo`（**重复创建两份**）、`dates_label`、`region_label` | `widget:41-59` | 选变量组（物理 / 生化） |
| 模型操作 | `refresh_btn` → `refresh_data_status` | `widget:68-69`、`:164-169` | 重扫数据状态，记录 `data_last_checked` |
|  | `predict_btn` → `start_prediction` | `widget:72-73`、`:347-380` | 启动 `PredictionThread` |
|  | `save_btn` → `save_results` | `widget:76-77`、`:601-641` | 导出 6 变量 ×7 天 `.npy` |
|  | `progress_label` | `widget:80-81` | 纯文本进度 |
| 时间控制 | `time_slider_group1/2` + `time_changed(group)` | `widget:91-113`、`:171-182` | 第 1..7 天切换，仅当前组生效时重绘 `:181` |
| 结果展示 | `result_tabs` + 6 画布 | `widget:116`、`:184-209` | 每变量一图 |
|  | `update_all_plots()` | `widget:408-425` | 遍历画布按当前组重绘 |
|  | `update_plot(var, day_idx)` | `widget:427-599` | cartopy 80×80 热图（`:481-548`）或纯 imshow 回退（`:550-597`） |
| 状态扫描 | `scan_available_dates_and_regions()` | `widget:211-295` | 探 `output_dir/<var>/step5_sliced/deta/<i>_<j>`，得 `valid_regions`（`i*10+j`）与 `available_dates` |
|  | `is_valid_region()` | `widget:329-345` | 任一 `.npy` 存在非 0 即视为海域 |
|  | `is_data_status_outdated()` | `widget:297-318` | 目录 mtime 比较 |
| 现象分析 | `analyze_btn` → `analyze_prediction_data` | `widget:145-146`、`:643-687` | 起 `AnalysisThread` |
|  | `display_analysis_result/_error` | `widget:689-695` | 回填文本框 |
| 组切换 | `update_model_group()` | `widget:320-327` | combo index+1 → 组号，然后重绘 |
| 预测完成 | `prediction_completed()` | `widget:386-406` | 按组存储结果、复位滑块、重绘 |

---

## 3. 数据流

### 3.1 原始 nc → 处理后 npy（目录与命名规则）

所有路径以 `Main_test.py:759` 的 `self.output_dir = "processed_data"` 为根（**相对 CWD**），进而由 `Main_test.py:801` 传入控件。

```
<output_dir>/                                    # = "processed_data"
└── <var>/                                       # analysed_sst / sos / dos / chl / o2 / nppv
    ├── step1_preprocessed/
    │   └── <var>/step1_temporary/day_001.npy …  # ⚠ 变量名重复嵌套一层，Main_test.py:2650
    ├── step2_turned/day_001.npy …               # flip_data            :2697-2699, 2717-2737
    ├── step3_processed/day_001.npy …            # interpolate_data     :2775-2777, 2870-2871
    │                                            # 或 apply_land_mask   :2893-2895, 2945-2946
    ├── step4_deta/day_001.npy …                 # compute_deta_data    :2982-2984, 3010-3011
    └── step5_sliced/                            # execute_processing   :2518-2538
        ├── processed/<i>_<j>/day_001.npy …      # slice_data           :3093-3098
        ├── deta/<i>_<j>/day_001.npy …           # slice_data           :2528-2531
        ├── mean/<i>_<j>.npy                     # slice_mean_data      :3142-3143
        └── vmd/mode_<k>/<i>_<j>/day_001.npy …   # 仅 dos，k=1..3        :3276-3287
<CWD>/land_mask/land0ocean1_min.npy              # 输入掩膜，Main_test.py:2464, 2552, 3026
<CWD>/land_mask/step5_sliced/<i>_<j>.npy         # 掩膜切片              :2553-2561, 3181-3182
<CWD>/mean_data/<var>_avg_array_80_min.npy       # 气候态均值            :2534, 3031-3032
```

网格与分块规则：整体 80×80（渤海 `[117.5,121.5]×[37,41]`），按 8×8 切成 10×10=100 个块（`Main_test.py:3087-3098`），块目录名 `"{row}_{col}"`，块 ID 与控件侧一致：`region_id = i*10 + j`，`i = region_id // 10`，`j = region_id % 10`（`widget:247-248`、`:762-764`、`:817-819`、`:898-900`）。

各步变换：
1. **step1**：`preprocess_variable` 把 NaN 填 0（`Main_test.py:2591`），4D 取 `[:,0,:,:]`（`:2607`），2D 补时间维（`:2629`）。
2. **step2**：`flip_array` 仅 `array[::-1]`（`:2679`），列镜像被注释掉（`:2683-2684`，注释说明"2024 年前数据需镜像"）。
3. **step3**：`scipy.interpolate.griddata(method='nearest')` 从 `original_size` 映射到 80（`:2824`）；再用掩膜修问题区（`:2827-2863`）；最后 `data_interp * land_mask`（`:2867`）。
4. **step4**：`deta_data = current_data - mean_array`（`:3007`）。
5. **step5**：纯切片落盘。
6. **VMD**（仅 `dos`，`:2541` 判定）：对每块每像素的 21（或全部）天序列做 3 模态分解（`:3242-3271`）。

### 3.2 npy → 模型输入 → 界面

```
PredictionThread.run                      widget:716-749
 ├─ dates_to_load = dates[-21:]           :720
 ├─ 按 model_group 选目录                  :724-727
 │    group1 → region_model_dir_dts (./regions_models_DTS)
 │    group2 → region_model_dir_cop (./regions_models_COP)
 └─ for region in valid_regions: run_region_prediction()   :733-738
     ├─ model_path = <model_dir>/<i>_<j>.model               :917-918
     ├─ Model_DTS(region_str) / Model_COP(region_str)       :924 / :927
     ├─ torch.load(model_path) → 去 "Model.model." 前缀       :930-944
     ├─ model.eval() / 可选 model.cuda()                     :945-949
     ├─ load_group1_data() / load_group2_data()             :966-969
     │    group1: analysed_sst/step5_sliced/deta/<i_j>
     │            sos/step5_sliced/deta/<i_j>
     │            dos/step5_sliced/vmd/mode_{1,2,3}/<i_j> （前缀 vmd1_/vmd2_/vmd3_）
     │            → np.stack → (21,8,8)                     :800-804
     │    group2: chl/o2/nppv 的 step5_sliced/deta/<i_j>    :822-837
     ├─ torch.from_numpy(...).unsqueeze(0).cuda()           :983-998
     ├─ predictions = model(*model_input)                   :1007-1008
     ├─ 7 天结果切出                                         :1016-1027
     └─ 回填 80×80 全局网格 [i*8:(i+1)*8, j*8:(j+1)*8]       :1030-1051
 → finished_signal(dict, group)                             :742
 → ModelPredictionWidget.prediction_completed               :386-406
 → update_all_plots → update_plot → canvas.draw()           :408-425, :427-599
```

界面显示约定：纬度方向反转 `lat = np.linspace(41, 37, 80)`（`widget:515`），`data[data==0]=np.nan` 视为陆地（`:519-520`），vmin/vmax 取自海洋数据（`:523-529`），每变量固定 colormap（`:467-474`）与单位（`:536-543`）。

### 3.3 预测结果 → LLM 分析

```
analyze_prediction_data                        widget:643-687
 → AnalysisThread(pred1, pred2, valid_regions, question, api_key, group)   :677-684
 → prepare_data_summary()                      :1104-1170
     · 0 视作陆地 → NaN                        :1128
     · valid_regions 生成掩膜                   :1132-1138
     · 每日 nanmean → avg_values                :1141-1147
     · 趋势/变化百分比                          :1149-1161
 → construct_prompt() :1172-1203 / construct_comprehensive_prompt() :1205-1247
 → call_llm_api()                              :1249-1282
     POST https://api.deepseek.com/v1/chat/completions   :1255
     Bearer {api_key}                          :1257
     model=deepseek-chat, temperature=1.0, max_tokens=1000  :1262-1268
 → result_signal(str) → analysis_result.setText  :689-691
```

### 3.4 实时监测数据流（与上面独立的一条支流）

`update_realtime_data()`（`Main_test.py:1773-1861`）：取 `da.time.values[-1]`（`:1784`）→ 若含 `depth` 取表层（`:1788-1798`）→ 取最近 7 天（`:1804-1815`）→ **对每个空间格点做二次多项式拟合**（`:1824-1844`）→ 外推下一时刻（`:1841`）→ 存 `self.realtime_data`（`:1851`）→ `update_map_display()` 把它当"实时值"叠加（`:2047-2057`）或 `plot_timeseries` 打红点（`:383-394`）。数据不足 7 天时退化为最新值（`:1852-1854`）。

---

## 4. 线程模型

### 4.1 线程与信号总表

| 类 | 行号 | 信号 | 行号 | 触发点 | 槽 |
|---|---|---|---|---|---|
| `DownloadWorker(QThread)` | `Main_test.py:503` | `progress(int,str)` | `:504` | 全程 emit（`0,5,10,15,20,25,30,35,40,45,50,85,95,100`，`:531-636`） | `update_download_progress` `:1437-1441` |
| | | `finished(list)` | `:505` | `:637` | `download_completed` `:1467-1508` |
| | | `error(str)` | `:506` | `:639`/`:641`/`:644` | `download_failed` `:1443-1465` |
| | | `credentials_required()` | `:507` | `:587` | `request_credentials` `:1412-1435` |
| `PredictionThread(QThread)` | `widget:698` | `progress_signal(str)` | `widget:699` | 区域循环内（`:721,729,735,741,804,849,869,871,880,886,892,906,908,953,955,960,972,975,1053`） | `update_progress` `:382-384` |
| | | `finished_signal(dict,int)` | `widget:700` | `:742` / 异常 `:749` | `prediction_completed` `:386-406` |
| `AnalysisThread(QThread)` | `widget:1056` | `result_signal(str)` | `widget:1057` | `:1100` | `display_analysis_result` `:689-691` |
| | | `error_signal(str)` | `widget:1058` | `:1102` | `display_analysis_error` `:693-695` |
| `QTimer realtime_timer` | `Main_test.py:762` | `timeout` | `:763` **与** `:1724` | `start(7200000)` = 2 小时 `:1725` | `update_realtime_view` `:1754-1771` |

### 4.2 异步边界

| 操作 | 是否异步 | 说明 |
|---|---|---|
| Copernicus 下载 | ✅ 线程 | `DownloadWorker.run` `:528-644`；重活在 `copernicusmarine.open_dataset` `:628` + `to_netcdf` `:632` |
| 全区域预测（100 区域 × GPU 推理） | ✅ 线程 | `PredictionThread.run` `:716-749` |
| LLM 现象分析 | ✅ 线程 | `AnalysisThread.run` `:1079-1102` |
| 数据处理全流程（step1-5 + VMD） | ❌ **同步跑在 GUI 线程** | `execute_processing` `:2432-2580` 直接调用，仅靠 `QApplication.processEvents()` 喘息（`:2473, 2671, 2700, 2743, 2758, 2877, 2885, 2952, 2960, 3017, 3050, 3104, 3111, 3150, 3189, 3213`） |
| 数据状态扫描 | ❌ 同步 | `widget:120` 在 `init_ui` 里同步执行，且 `is_valid_region` 会对每个文件 `np.load` 全读（`widget:339`） |
| 实时监测刷新 | ✅ 定时器 | 2 小时一次；`update_realtime_view` 内部含逐点 `polyfit`（`Main_test.py:1824-1841`），在 GUI 线程执行 |
| 绘图 | ❌ 同步 | `plot_spatial`/`plot_timeseries`/`update_plot` 均在 GUI 线程，`canvas.draw()` |

### 4.3 进度驱动方式（三种并存，互不统一）

1. **QProgressBar**（状态栏 `Main_test.py:810-813`）：**仅下载**使用。`initiate_download` 先 `setValue(0)`+`setVisible(True)`（`:1404-1405`），`update_download_progress` 逐次 `setValue`（`:1439`），完成/失败时 `setVisible(False)`（`:1469`/`:1445`）。百分比完全由线程内硬编码的里程碑决定，不代表真实字节进度。
2. **QLabel 文本**（模型预测）：`progress_label`（`widget:80-81`）只打印字符串，无百分比、无条。
3. **日志文本**（数据处理）：`process_log.append(...)` 即进度，`%` 由 `(idx+1)/num_files*100` 手工算（`:2669-2670`、`:2741-2742`、`:2875-2876`、`:3015-3016`、`:3103-3104`），并靠 `processEvents()` 刷新。

### 4.4 线程协作中的问题

- **凭据握手**：`DownloadWorker.run` 在无凭据时 emit `credentials_required`（`:587`）后进入 `while not self.username or not self.password: QThread.msleep(100)` 忙等（`:589-593`）。GUI 线程 `request_credentials` 用 `dialog.exec_()`（`:1415`）开嵌套事件循环弹窗，成功后从 **GUI 线程** 调 `set_credentials`（`:1427`）写 worker 字段——跨线程写无锁，属数据竞争。
- **取消是假的**：`cancel()` `:646-648` 只置 `canceled=True`；只有忙等循环里检查该标志（`:590`），真正的 `open_dataset`（`:628`）与 `to_netcdf`（`:632`）期间完全不检查，因此"取消下载"按钮（`:1179-1182`、`:1510-1513`）在大文件下载时无效。
- **实时定时器重复连接**：`Main_test.py:763`（`__init__`）与 `:1724`（每次点"开始实时监测"）各 `connect` 一次，同一 `timeout` 被累积连接 N 次 → 第 N 次启动后每次超时会执行 N 次 `update_realtime_view`（每次含 80×80 逐点 polyfit，代价爆炸）。
- **线程对象不判重**：`start_prediction` 直接新建 `self.predict_thread`（`widget:368`），`analyze_prediction_data` 直接新建 `self.analysis_thread`（`widget:677`），未检查 `isRunning()`；重复点击会并发多线程同时改 `combined_results`。
- **无 progress 中断**：`finished_signal` 在异常时也发空 dict（`widget:749`），UI 无法区分"失败"与"完成 0 区域"。
- **GPU 强制**：`model.cuda()` 有 `is_available` 守卫（`widget:948-951`），但张量 `.cuda()` 无条件调用（`widget:983-998`、`:1004`），且 `torch.load` 未给 `map_location`（`widget:930`）——CPU-only 机器必然崩在 `:983` 或 `:930`，与 `:950-951` "警告: 使用CPU进行预测"的意图自相矛盾。

---

## 5. 外部依赖与配置

### 5.1 第三方库

| 库 | 导入位置 | 用途 | 备注 |
|---|---|---|---|
| PyQt5 | `Main_test.py:12-18` | GUI | |
| numpy | `Main_test.py:4` | 数组 | |
| xarray | `Main_test.py:5` | 读 nc | `xr.open_dataset` `:452` |
| scipy.interpolate.griddata | `Main_test.py:7` | 插值到 80×80 | `:2824`, `:2849` |
| scipy.interpolate.interp1d | `Main_test.py:22` | VMD 模态长度对齐 | `:3263` |
| matplotlib / FigureCanvasQTAgg / Figure | `Main_test.py:6-9`、`widget:9-10` | 绘图 | |
| cartopy | `Main_test.py:10-11`、`:20`；`widget:481-483`（函数内） | 投影/海岸线/网格线 | |
| vmdpy.VMD | `Main_test.py:21` | VMD 分解 | 唯一调用 `:3255` |
| copernicusmarine | `Main_test.py:28`（try）+ `:609` | 数据下载 | 可选，缺失时 `CMAvailable=False` |
| torch | `widget:920`、`:978`（函数内） | 模型推理 | 顶层未导入 |
| requests + json | `widget:1252-1253`（函数内） | 调 DeepSeek | |
| ocean_models_DTS / ocean_models_COP | `widget:11-12`（`import *`） | `Model_DTS`/`Model_COP` 定义 | 文件未在本次通读范围 |
| shutil | `Main_test.py:3`；`widget:2248`（局部） | 清理/导出 | |

### 5.2 账号与密钥

| 项 | 位置 | 说明 |
|---|---|---|
| **DeepSeek API Key（明文）** | `widget:29` | `sk-<REDACTED-请使用环境变量>`，注释写着"替换为您的API密钥"却直接硬编码提交 |
| 同上（旧副本） | `model_prediction_widget_original.py:29` | 同一把 key，泄露面翻倍 |
| key 传递链 | `widget:682` → `:1076` → `:1257` | 作为构造参数传入线程再拼进 `Authorization: Bearer` |
| LLM 端点/模型/超参 | `widget:1255`（`https://api.deepseek.com/v1/chat/completions`）、`:1262`（`deepseek-chat`）、`:1267`（`temperature: 1.0`）、`:1268`（`max_tokens: 1000`） | |
| Copernicus 账号 | 输入框 `Main_test.py:79-87`；`get_credentials` `:108`；仅存内存 `self.username/self.password` `:769-771`、`:1420-1422` | 勾选"记住"（`:98-100`）也只记在内存，进程退出即丢 |
| 环境变量备用凭据 | `Main_test.py:577-578` | `COPERNICUS_USERNAME` / `COPERNICUS_PASSWORD` |
| 注册链接 | `Main_test.py:93` | `https://marine.copernicus.eu/auth/login` |

### 5.3 写死路径 / 目录

| 路径 | 位置 | 风险 |
|---|---|---|
| `"processed_data"`（输出根） | `Main_test.py:759`，传给控件 `:801` | 相对 CWD，换工作目录即失效 |
| `"./regions_models_DTS"` | `widget:20`、`:703` | 相对 CWD |
| `"./regions_models_COP"` | `widget:21`、`:704` | 相对 CWD，且该目录**当前不可读** |
| 模型文件名 `<i>_<j>.model` | `widget:917` | |
| `"land_mask"` | `Main_test.py:2464`、`:2552` | 相对 CWD |
| `"land_mask/land0ocean1_min.npy"` | `Main_test.py:3026` | 硬编码返回，无 UI 可选（注释 `:3024-3025` 自认"目前使用固定路径"） |
| `"mean_data"` + `<var>_avg_array_80_min.npy` | `Main_test.py:2534`、`:3031-3032`、`:3039` | 相对 CWD |
| 数据源下拉默认目录 `os.path.expanduser("~")` | `Main_test.py:1157`、`:1209`、`:1357` | |
| 渤海范围 `[117.5, 121.5, 37, 41]` | `Main_test.py:136`、`:743`；`widget:490`、`:511-512`、`:1883-1884`、`:258-259` | **6 处重复硬编码** |
| 默认点 `[119.5, 39.0]` | `Main_test.py:744` | |
| 网格/块常量 80 / 8 / 10 | `Main_test.py:3087-3098`、`:3225`；`widget:513-515`、`:1033`、`:1036-1037`、`:1136-1138` | 魔法数遍布两文件 |
| 窗口尺寸 1400×900 | `Main_test.py:775` | |

### 5.4 模型超参与业务常量

| 参数 | 值 | 位置 |
|---|---|---|
| VMD 模态数 K | 3 | `Main_test.py:3192` |
| VMD 带宽 alpha | 0.2 | `Main_test.py:3193` |
| VMD 时间步 tau | 0.2 | `Main_test.py:3194` |
| VMD DC / init / tol | 0 / 1 / 1e-9 | `Main_test.py:3195-3197` |
| VMD 触发条件 | `var_name.lower() in ["dos"]` | `Main_test.py:2541` |
| 输入时间窗 | 21 天（`dates[-21:]`） | `widget:720`、`:964`；数据集门槛 `:2392` |
| 预测步长 | 7 天（`range(7)`） | `widget:1016`、`:1024`、`:1040`、`:630` |
| 空间网格 | 80×80，块 8×8，10×10 | `Main_test.py:3082-3088`；`widget:513-515` |
| 实时反演拟合 | `np.polyfit(deg=2)` 最近 7 天外推一步 | `Main_test.py:1837-1841` |
| 实时定时周期 | 7200000 ms（2 小时） | `Main_test.py:1725`、文案 `:1730` |
| 内存截断阈值 | 数据集名超 30 字符截断 | `Main_test.py:1479-1482`、`:2114-2117` |
| 滑块范围 | 1..7 | `widget:92`、`:105` |
| colormap / 单位表 | 6 变量各一套 | `widget:467-474` / `:536-543` |

### 5.5 元信息（写死在 UI 文本里）

版本 1.0.0、发布日期 2025-07-18、开发者 `YuxiWang-HEU`（`Main_test.py:3579-3581`）；版权 `:3589`；技术支持邮箱 `wang_yuxi@hrbeu.edu.cn` 与站点 `https://www.oceandata.solutions`（`:3598-3599`）；帮助页数据服务链接 `:3545-3547`。

---

## 6. 关键算法调用点

| 算法 | 定义 | 调用链 | 参数 |
|---|---|---|---|
| **VMD 分解** | `perform_vmd_decomposition()` `Main_test.py:3186-3289` | `execute_processing` `:2541-2543`（仅当变量名为 `dos`）→ 遍历 `step5_sliced/deta` 的每个块 `:3207` → 对块内 8×8 每点 `:3242-3244` → `VMD(signal, alpha, tau, K, DC, init, tol)` `:3255` | K=3, alpha=0.2, tau=0.2, DC=0, init=1, tol=1e-9（`:3192-3197`）；模态长度不等于原始长度时用 `interp1d(kind='linear', fill_value="extrapolate")` 拉伸（`:3259-3264`）；任一点失败则 3 个模态全部退化为原信号（`:3270-3271`）；全 0 块跳过（`:3234-3236`）、全 0 点跳过（`:3247-3250`） |
| **插值统一到 80×80** | `interpolate_data()` `Main_test.py:2755-2880` | `execute_processing` `:2507-2508`（当 `spatial_size != 80`） | `griddata(points, values, (xv_new,yv_new), method='nearest')` `:2824`；掩膜/数据冲突区二次修复 `:2849-2857`；残留用海洋均值兜底 `:2860-2863`；`final_data = data_interp * land_mask` `:2867` |
| **线性插值（VMD 后处理）** | `interp1d` `Main_test.py:3263` | 同上 | `kind='linear'` |
| **注意力/深度模型推理** | `Model_DTS` / `Model_COP`（`ocean_models_DTS.py` / `ocean_models_COP.py`，经 `widget:11-12` 导入） | `run_region_prediction()` `widget:895-1053`：构造 `:924`/`:927` → `torch.load` `:930` → 去前缀 `:934-941` → `load_state_dict` `:944` → `eval()` `:945` → `cuda()` `:949` → `with torch.no_grad(): model(*model_input)` `:1007-1008` | 输入签名：组1 `(vmd1, vmd2, vmd3, sst, sos)` 均为 `(1,21,8,8)` `:989`；组2 `(chl, o2, nppv)` `:1000`；输出组1 `(density, temp, salt)` `:1013`；组2 `(chl, o2, pp)` `:1022`；每项 `[0, day]` `:1017-1019` |
| **多项式拟合（实时反演）** | `update_realtime_data()` `Main_test.py:1773-1861` | Tab「监测分析」实时模式定时器 `:1754-1771` | `np.polyfit(time_index, series, 2)` `:1837` → `np.poly1d` `:1838` → `poly(len(series))` 外推 `:1841`；拟合异常回退末值 `:1842-1844`；全 NaN/全 0 点置 NaN `:1830-1832` |
| **上下翻转** | `flip_array()` `Main_test.py:2676-2686` | `flip_data()` `:2733` | `array[::-1]`，列镜像被注释 `:2683-2684` |
| **偏差（去均值）** | `compute_deta_data()` `Main_test.py:2957-3020` | `execute_processing` `:2515` | `current_data - mean_array` `:3007` |
| **区域切片** | `slice_data()` `Main_test.py:3047-3106` | `:2522-2531` | `data[row*8:(row+1)*8, col*8:(col+1)*8]` `:3090` |
| **陆地掩膜应用** | `apply_land_mask()` `Main_test.py:2882-2955` | `:2511` | `data * land_mask` `:2942` |
| **大模型文本生成** | `AnalysisThread.call_llm_api()` `widget:1249-1282` | `analyze_prediction_data` `:687` | 见 §3.3 |

---

## 7. 明显的问题与技术债

### 7.1 安全类

1. **明文 API Key 硬编码**：`widget:29`（`sk-<REDACTED-请使用环境变量>`），并经 `:682`→`:1076`→`:1257` 用于 `Authorization` 头；旧副本 `model_prediction_widget_original.py:29` 同样存在。应改为环境变量/配置文件并立即吊销该 key。
2. **未校验的 checkpoint 反序列化**：`torch.load(model_path)` `widget:930` 无 `weights_only=True`（PyTorch 2.6 起默认才算安全），加载来源可被替换的 `.model` 文件存在 pickle 执行风险；同时无 `map_location` 导致 GPU 训练权重无法在 CPU 加载（与 `:950-951` 的 CPU 回退意图冲突）。
3. **凭据跨线程无锁写入**：`request_credentials` 在 GUI 线程写 worker 字段（`Main_test.py:1427`），worker 在 `:589-593` 忙等读取。

### 7.2 路径与部署类

4. **全部关键路径相对 CWD**：`processed_data`（`:759`）、`./regions_models_DTS`/`./regions_models_COP`（`widget:20-21`、`:703-704`）、`land_mask`（`:2464`、`:3026`）、`mean_data`（`:3031`）。从任何非工程根目录启动即全链路失效，且失败信息只是日志里的"找不到"。
5. **step1 目录多重嵌套**：`save_preprocessed_data` 在 `base_folder`（本身已含变量名）之再拼一层 `var_name`（`:2650`），产出 `processed_data/<var>/step1_preprocessed/<var>/step1_temporary/`。`flip_data` 又整目录 `shutil.rmtree`（`:2747`），路径语义混乱。
6. **文件命名约定两处不一致**：处理链产出 `day_001.npy`（`:2664`），而控件 `load_var_data` 首先尝试 `{date}.npy` 与 `day_{date}.npy`（`widget:855-856`）。当前能跑通只是因为 `scan_available_dates_and_regions` 从文件名反推出的 `date` 恰好是 `day_001` 这种串（`widget:266-267`），属于"靠巧合对齐"。

### 7.3 逻辑/正确性类

7. **缺失日期静默复用同一文件**：`widget:867` `closest_file = sorted(all_files)[-1]`——只要文件名对不上，就把字典序最大的那个文件当成该日数据，21 天序列可能全部是同一个文件；缺失时更会直接塞 `np.zeros((8,8))`（`:872`、`:887`）。无任何告警升级。
8. **模型组下拉框重复创建**：`widget:41-43` 建了一个 `model_group_combo` 并加入布局，`:56-59` 又建一个同名变量覆盖前一个并再次加入布局。界面上出现两个"变量组"下拉，第一个完全无响应（未连信号）。
9. **实时定时器重复连接**：`Main_test.py:763` 与 `:1724`，每点一次"开始"多连一次（见 §4.4）。
10. **强制 `.cuda()`**：`widget:983-998`、`:1004`，无设备判断。
11. **NaN 化之后再做 0 掩膜**：`widget:519-520` 先把 0 变 NaN，`:555` 再 `land_mask = (data == 0)` 必然全 False；`:561-564` 的 `np.min` 又会因 NaN 得 NaN。回退分支（cartopy 缺失时）实际不可用。
12. **预测结果残留**：`update_all_plots` 只重绘 `prediction_data` 里有的变量（`widget:417-418`），切换模型组时未清空上一组画布，旧图会留在当前组界面上（误导性显示）。
13. **`save_results` 硬编码 7 天**：`widget:630` `for day in range(7)`，与 `days_data` 实际长度解耦，短于此即 IndexError（被 `:640-641` 的宽 except 吞掉，只显示"保存失败"）。
14. **`is_valid_region` 全量读盘**：`widget:339` 对区域内每个 `.npy` `np.load`，最坏 100 区域 × N 天全量读，且发生在 `init_ui`（`:120`）同步路径上。
15. **`data_last_checked` 的 mtime 判定脆弱**：`widget:297-318` 用目录 mtime 与本地时间戳比较，网络盘/时钟偏差下会永远"过期"或永远"新鲜"。
16. **形状不符静默篡改**：`widget:879-882` 截断/补零到 `(8,8)`，`:1045-1046` 不符就整体置零——错误被降级成"看起来正常的图"。
17. **命名误导**：变量 `dos` 在 DATASETS 里叫"海表密度"（`Main_test.py:674`），处理代码里注释称 "SSD"（`:2542`），预测侧又用 vmd1-3 当作密度输入（`widget:985-989`），同一物理量三个名字。
18. **`start_download` 双分支重复调用**：`:1380-1383` 与 `:1399` 都走 `initiate_download`，分支仅差日志，逻辑冗余易致后续改动走岔。

### 7.4 异常处理

19. **裸 `except:` / `except: pass`**：`Main_test.py:220-221`（时间标题）、`:317-318`（状态检查）、`:352-356`（深度选择）、`:1810-1813`、`:1842-1844`（拟合失败）、`:2694-2695`（日号解析）、`:3477-3478`（年段解析）。
20. **宽 `except Exception` 只打印**：`:241-245`（绘图）、`:411-416`（时序）、`:640-644`（下载）、`:1052-1054`（变量选择）、`:290-295`（扫描）；`widget:744-749`（预测整体失败只 emit 空 dict）、`:1101-1102`（分析失败）、`:1281-1282`（API 异常二次包装）。
21. **错误态与正常态不可区分**：`finished_signal` 失败也发 `{}`（`widget:749`），UI 显示"预测完成"（`:741`）后 `prediction_completed` 照样报"全区域预测完成"（`:406`）。

### 7.5 死代码 / 不一致

22. **旧数据管理页残留**：`Main_test.py:2156-2252` 的 `update_data_management_list` / `show_selected_metadata` / `remove_selected_datasets` / `export_selected_datasets` 引用从未创建的 `self.data_list`（`:2158`、`:2161`、`:2184`…）与 `self.data_metadata_view`（`:2186`、`:2193`、`:2206`）——一旦被调用即 `AttributeError`；且 `:2180` 每次调用都重复 `connect`。
23. **菜单项空实现**：`new_project` / `open_project` / `save_project`（`:3612-3622`）全为 `pass`，但"文件"菜单三项都连着它们（`:825-835`）。
24. **入口给不存在的控件设属性**：`:3916-3926` 给 `lat_up_btn`/`lat_down_btn`/`lon_up_btn`/`lon_down_btn` 设 `objectName`，而这四个控件从未创建（QSS 里 `#latBtn`/`#lonBtn` 样式 `:3682-3715` 因此永不生效）。
25. **未使用的导入/变量**：`QTreeWidget`（`:15`）、`QStandardItem`（`:18`）、`get_selected_variables`（`:1287-1299` 定义后无人调用）、`self.prediction_results`（`widget:22`）；`import shutil` 在 `:3` 已导入，`:2248` 又局部 `import shutil`。
26. **整段注释死代码**：`Main_test.py:3947-4156`（210 行旧 QSS + 两个旧 main），增加维护噪音。
27. **控件语义混用**：`current_prediction_group` 同时表示"当前显示组"（`widget:27`、`:323`、`:401`）与"combo 序号+1"（`:322`、`:366`），配合 `update_model_group` 的副作用容易错位。

### 7.6 重复代码

28. **绘图代码双份**：`Main_test.py:130-155`（cartopy 投影/地物/网格线）与 `widget:486-508` 几乎逐行相同；widget 内 `cartopy` 又在 `:481-483` 重复 import。
29. **单位表三份**：`widget:536-543`、`:574-581` 与 `AnalysisThread.UNITS` `:1060-1067`。
30. **colormap 与单位在 try/except 两分支各写一遍**：`widget:467-474` / `:536-543` 与 `:574-581`。
31. **Prompt 构造器两份高度相似**：`widget:1172-1203` 与 `:1205-1247`（变量循环体逐行相同）。
32. **DATASETS 重复条目**：`Main_test.py:668-681` 与 `:684-697` 除 dataset_id 外完全一致，可合并为参数化配置。
33. **区域索引换算散布**：`i*8`/`j*8` 在 `Main_test.py:1036-1037` 与 `widget:1136-1138`、`588-592`、`899-900`、`762-764` 各写一遍。
34. **文件遍历 + "已处理跳过"样板**：`flip_data`/`interpolate_data`/`apply_land_mask`/`compute_deta_data`/`slice_data`（`Main_test.py:2697-3106`）五段结构近乎相同，可抽公共遍历器。

### 7.7 与当前磁盘故障直接相关（重要运行结论）

35. `regions_models_COP` 不可读 ⇒ 第二组（叶绿素/溶解氧/初级生产力）**必然全区域失败**：`widget:917-918` 的 `os.path.exists(model_path)` 对不可读目录返回 False（或抛 OSError），`:960` 打印"模型不存在"后 `return`，最终 `combined_results` 为空、`finished_signal` 发 `{}`，界面仍显示"预测完成"。
36. `processed_data/analysed_sst` 不可读 ⇒ 第一组也走不通：`scan_available_dates_and_regions` 优先探测该变量（`widget:220-229`），失败即落入 `:290-295` 的"扫描失败"，`valid_regions`/`available_dates` 双空 → `start_prediction` 直接返回（`:354-359`）；即便扫描绕过，`load_group1_data` 首步即 `:767-771` 返回 `None`，每个区域在 `:971-973` 被判"无法加载数据"。
37. 任何对该两个目录的递归访问（`os.walk`、`glob('**')`）在损坏文件系统上会直接抛 `OSError 1392` 使进程崩溃，因此**不能**把现有"扫描整个变量树"的写法扩展到这两处。

---

## 附：本次未读取/未能验证的部分

| 项 | 原因 |
|---|---|
| `forecast_system\regions_models_COP\` 内容 | 文件系统损坏，不可读；未做目录列举 |
| `forecast_system\processed_data\analysed_sst\` 内容 | 同上 |
| `ocean_models_DTS.py` / `ocean_models_COP.py` | 超出本次指定通读范围，仅记录调用侧签名与行为 |
| `Main_original.py`（4108 行）其余部分 | 仅按要求读前 50 行；已确认与 `Main_test.py` 同源且同样含明文 key 与相对路径 |
| `model_prediction_widget_original.py`（1282 行）其余部分 | 仅读前 50 行；与 `model_prediction_widget.py` 前 50 行完全一致（同 key、同目录常量） |
