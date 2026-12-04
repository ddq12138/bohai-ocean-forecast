import os
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
                             QLineEdit, QPushButton, QFileDialog, QTextEdit, QGridLayout,
                             QComboBox, QTabWidget, QSlider)
from PyQt5.QtCore import Qt, QDate, QThread, pyqtSignal
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from ocean_models_DTS import *
from ocean_models_COP import *


# --------------------------------------------------------------------------
# 设备与权重加载工具
# --------------------------------------------------------------------------
# 原实现在构造张量和模型时无条件调用 .cuda()，在无 GPU 的机器上必然崩溃，
# 与代码里「使用 CPU 进行预测」的回退分支自相矛盾。这里统一做设备探测。
#
# MODEL_MODE 控制模型前向语义：
#   "legacy" —— 与历史训练权重完全一致的前向（默认，保证已有 .model 可用）
#   "fixed"  —— 修复版前向（输出头加激活、去 Transformer 后 ReLU、加位置编码）
# 需要重新训练时才切到 "fixed"。
MODEL_MODE = "legacy"


def resolve_device():
    """返回可用的 torch 设备：有 CUDA 用 GPU，否则退回 CPU。"""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def torch_load_safe(path, device):
    """
    加载 checkpoint。显式指定 map_location，避免「GPU 训练的权重在 CPU 上加载失败」；
    优先关闭 weights_only 以兼容旧格式，旧版本 torch 不支持该参数时自动回退。
    """
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


# 每个变量对应的目录级环境变量
_VAR_ENV_ALIAS = {
    "analysed_sst": "BOHAI_SST_DIR",
    "sos": "BOHAI_SSS_DIR",
    "dos": "BOHAI_SSD_DIR",
}


def resolve_var_dir(output_dir, var_name, *parts):
    """
    解析 ``<变量目录>/<parts...>``，支持三级回退：

      1. 环境变量（BOHAI_SST_DIR 等）显式指定的变量目录
      2. ``output_dir``（默认 processed_data）
      3. ``processed_data_*`` 备份目录

    原实现直接把 ``os.path.join(self.output_dir, ...)`` 当目录使用，
    主数据目录一旦损坏（如 analysed_sst）整组预测就失败。这里做与
    模型侧 ``ocean_models_DTS.resolve_dataset_path`` 一致的回退。
    """
    import glob

    roots = []
    alias = _VAR_ENV_ALIAS.get(var_name)
    if alias and os.environ.get(alias):
        roots.append(os.environ[alias])
    roots.append(output_dir)
    for d in sorted(glob.glob("processed_data_*")):
        if os.path.isdir(d):
            roots.append(d)

    for root in roots:
        cand = os.path.join(root, var_name, *parts)
        if os.path.isdir(cand):
            return cand
    return os.path.join(roots[0], var_name, *parts)


class ModelPredictionWidget(QWidget):
    def __init__(self, parent, output_dir):
        super().__init__(parent)
        self.parent = parent
        self.output_dir = output_dir
        self.region_model_dir_dts = "./regions_models_DTS"  # 第一组模型存储路径
        self.region_model_dir_cop = "./regions_models_COP"  # 第二组模型存储路径
        self.prediction_results = {}
        self.available_dates = []  # 存储可用日期
        self.valid_regions = []  # 存储有效海洋区域的ID
        self.complete_prediction_group1 = {}  # 存储第一组模型预测结果
        self.complete_prediction_group2 = {}  # 存储第二组模型预测结果
        self.current_prediction_group = 1     # 当前显示的预测组，默认为1
        self.data_last_checked = None  # 记录上次检查数据的时间
        # 从环境变量读取，避免密钥进入版本库；本地运行前请设置 DEEPSEEK_API_KEY
        self.api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout()

        # 1. 数据选择区域（修改）
        data_group = QGroupBox("数据选择")
        data_layout = QHBoxLayout()

        # 移除数据目录选择和日期选择，自动使用处理后的数据
        # 注意：此处原有第二份重复创建的 model_group_combo（未连接任何信号），
        # 已在本次修复中移除。下拉框统一由下方「模型组」那一份负责。

        # 添加日期显示
        self.dates_label = QLabel("可用日期: 无")
        data_layout.addWidget(self.dates_label)

        # 修改区域选择部分
        data_layout.addWidget(QLabel("区域:"))
        self.region_label = QLabel("将自动预测所有有效区域")
        data_layout.addWidget(self.region_label)

        # 添加模型组选择
        data_layout.addWidget(QLabel("模型组:"))
        self.model_group_combo = QComboBox()
        self.model_group_combo.addItems(["海表温度/盐度/密度", "叶绿素/溶解氧/初级生产力"])
        self.model_group_combo.currentIndexChanged.connect(self.update_model_group)
        data_layout.addWidget(self.model_group_combo)

        data_group.setLayout(data_layout)

        # 2. 模型操作区域
        model_group = QGroupBox("模型操作")
        model_layout = QHBoxLayout()

        # 添加刷新按钮
        refresh_btn = QPushButton("刷新数据状态")
        refresh_btn.clicked.connect(self.refresh_data_status)
        model_layout.addWidget(refresh_btn)

        predict_btn = QPushButton("执行全区域预测")
        predict_btn.clicked.connect(self.start_prediction)
        model_layout.addWidget(predict_btn)

        save_btn = QPushButton("保存结果")
        save_btn.clicked.connect(self.save_results)
        model_layout.addWidget(save_btn)

        self.progress_label = QLabel("就绪")
        model_layout.addWidget(self.progress_label)

        model_group.setLayout(model_layout)

        # 3. 时间控制组
        time_group = QGroupBox("时间控制")
        time_layout = QGridLayout(time_group)

        # 第一组模型时间滑块
        time_layout.addWidget(QLabel("模型组1时间步:"), 0, 0)
        self.time_slider_group1 = QSlider(Qt.Horizontal)
        self.time_slider_group1.setRange(1, 7)
        self.time_slider_group1.setValue(1)
        self.time_slider_group1.setTickPosition(QSlider.TicksBelow)
        self.time_slider_group1.setTickInterval(1)
        self.time_slider_group1.valueChanged.connect(lambda: self.time_changed(1))
        time_layout.addWidget(self.time_slider_group1, 0, 1)

        self.time_label_group1 = QLabel("1/7")
        time_layout.addWidget(self.time_label_group1, 0, 2)

        # 第二组模型时间滑块
        time_layout.addWidget(QLabel("模型组2时间步:"), 1, 0)
        self.time_slider_group2 = QSlider(Qt.Horizontal)
        self.time_slider_group2.setRange(1, 7)
        self.time_slider_group2.setValue(1)
        self.time_slider_group2.setTickPosition(QSlider.TicksBelow)
        self.time_slider_group2.setTickInterval(1)
        self.time_slider_group2.valueChanged.connect(lambda: self.time_changed(2))
        time_layout.addWidget(self.time_slider_group2, 1, 1)

        self.time_label_group2 = QLabel("1/7")
        time_layout.addWidget(self.time_label_group2, 1, 2)

        # 4. 结果展示区域
        self.result_tabs = QTabWidget()
        self.init_result_tabs()

        # 自动扫描可用日期和有效区域
        self.scan_available_dates_and_regions()  # 修改这里

        # ========== 修改现象分析功能 ==========
        # 现象分析组
        analysis_group = QGroupBox("现象分析")
        analysis_layout = QVBoxLayout(analysis_group)

        # 分析组选择
        analysis_group_layout = QHBoxLayout()
        analysis_group_layout.addWidget(QLabel("分析组:"))
        self.analysis_group_combo = QComboBox()
        self.analysis_group_combo.addItems([
            "海表温度/盐度/密度",
            "叶绿素/溶解氧/初级生产力",
            "综合分析"
        ])
        analysis_group_layout.addWidget(self.analysis_group_combo)
        analysis_layout.addLayout(analysis_group_layout)

        # 问题输入框
        self.question_input = QLineEdit()
        self.question_input.setPlaceholderText("输入您的问题（例如：海表密度7天是怎样变化的？）")
        analysis_layout.addWidget(self.question_input)

        # 分析按钮
        analyze_btn = QPushButton("分析预测数据")
        analyze_btn.clicked.connect(self.analyze_prediction_data)
        analysis_layout.addWidget(analyze_btn)

        # 分析结果展示
        self.analysis_result = QTextEdit()
        self.analysis_result.setReadOnly(True)
        self.analysis_result.setMinimumHeight(100)
        analysis_layout.addWidget(self.analysis_result)
        # ========== 结束修改 ==========

        # 整合布局
        main_layout.addWidget(data_group)
        main_layout.addWidget(model_group)
        main_layout.addWidget(time_group)
        main_layout.addWidget(analysis_group)
        main_layout.addWidget(self.result_tabs)
        self.setLayout(main_layout)

    def refresh_data_status(self):
        """刷新数据状态"""
        self.progress_label.setText("刷新数据状态...")
        self.scan_available_dates_and_regions()
        self.data_last_checked = datetime.now()
        self.progress_label.setText("数据状态已刷新")

    def time_changed(self, group):
        """时间滑块变化 - 根据组号处理"""
        if group == 1:
            value = self.time_slider_group1.value()
            self.time_label_group1.setText(f"{value}/7")
        else:
            value = self.time_slider_group2.value()
            self.time_label_group2.setText(f"{value}/7")

        # 仅在当前模型组匹配时才更新可视化
        if self.current_prediction_group == group:
            self.update_all_plots()

    def init_result_tabs(self):
        """初始化结果标签页"""
        variables = [
            'Sea Surface Temperature',
            'Sea Surface Salinity',
            'Sea Surface Density',
            'Chlorophyll',
            'Dissolved Oxygen',
            'Primary Productivity'
        ]
        self.tab_canvases = {}

        for var in variables:
            tab = QWidget()
            layout = QVBoxLayout()

            # 创建Matplotlib画布
            fig = Figure(figsize=(10, 8))
            canvas = FigureCanvas(fig)

            layout.addWidget(canvas)
            tab.setLayout(layout)
            self.result_tabs.addTab(tab, var)

            # 保存画布引用
            self.tab_canvases[var] = {'fig': fig, 'canvas': canvas}

    def scan_available_dates_and_regions(self):
        """扫描可用日期和有效区域 - 使用0_0到9_9格式"""
        try:
            # 清空之前的状态
            self.available_dates = []
            self.valid_regions = []

            # 扫描有效区域 - 使用任一变量目录作为参考
            # 尝试不同的变量目录
            possible_vars = ["analysed_sst", "sos", "dos", "chl", "o2", "nppv"]
            base_var_folder = None

            # 查找存在的变量目录
            for var in possible_vars:
                test_path = os.path.join(self.output_dir, var, "step5_sliced", "deta")
                if os.path.exists(test_path):
                    base_var_folder = test_path
                    print(f"使用变量目录: {base_var_folder}")
                    break

            if base_var_folder is None:
                print("错误: 找不到有效的变量目录")
                self.region_label.setText("错误: 找不到变量目录")
                return

            # 检测有效区域
            self.valid_regions = []

            # 遍历所有可能的区域 (0_0 到 9_9)
            for i in range(10):  # 行索引 0-9
                for j in range(10):  # 列索引 0-9
                    region_folder_name = f"{i}_{j}"
                    region_folder = os.path.join(base_var_folder, region_folder_name)

                    # 检查是否是有效区域
                    if self.is_valid_region(region_folder):
                        # 存储区域标识符 (i*10 + j)
                        region_id = i * 10 + j
                        self.valid_regions.append(region_id)
                        print(f"添加有效区域: {region_id} ({region_folder_name})")

            # 扫描日期
            self.available_dates = []
            if self.valid_regions:
                # 使用第一个有效区域的文件夹
                first_region_id = self.valid_regions[0]
                i = first_region_id // 10
                j = first_region_id % 10
                region_folder_name = f"{i}_{j}"
                region_folder = os.path.join(base_var_folder, region_folder_name)

                if os.path.exists(region_folder):
                    for file in os.listdir(region_folder):
                        if file.endswith(".npy"):
                            # 提取日期部分（例如：20230101.npy）
                            date_str = file.split(".")[0]
                            self.available_dates.append(date_str)

            # 去重并排序日期
            self.available_dates = sorted(set(self.available_dates))

            # 显示信息 - 优化日期显示
            self.region_label.setText(f"有效区域: {len(self.valid_regions)}个")

            # 优化显示：最多显示3个日期
            if len(self.available_dates) == 0:
                self.dates_label.setText("可用日期: 无")
            elif len(self.available_dates) <= 3:
                self.dates_label.setText(
                    f"可用日期({len(self.available_dates)}): {', '.join(self.available_dates)}")
            else:
                # 只显示最新的3个日期
                display_dates = ", ".join(self.available_dates[-3:])
                self.dates_label.setText(f"可用日期({len(self.available_dates)}): 最近3个日期 - {display_dates}")

            print(f"扫描完成: 找到 {len(self.valid_regions)} 个有效区域, {len(self.available_dates)} 个可用日期")
            # 打印所有日期以便调试
            print(f"所有可用日期: {self.available_dates}")

        except Exception as e:
            print(f"扫描失败: {e}")
            self.valid_regions = []
            self.available_dates = []
            self.region_label.setText("区域: 扫描失败")
            self.dates_label.setText("可用日期: 扫描失败")

    def is_data_status_outdated(self):
        """检查数据状态是否过期"""
        if not self.data_last_checked:
            return True  # 从未检查过，视为过期

        # 检查数据目录的最后修改时间
        try:
            # 检查任一变量目录的最后修改时间
            possible_vars = ["analysed_sst", "sos", "dos", "chl", "o2", "nppv"]
            latest_mod_time = 0

            for var in possible_vars:
                var_path = os.path.join(self.output_dir, var)
                if os.path.exists(var_path):
                    mod_time = os.path.getmtime(var_path)
                    if mod_time > latest_mod_time:
                        latest_mod_time = mod_time

            # 如果数据目录在最后一次检查后有修改，则状态过期
            return latest_mod_time > self.data_last_checked.timestamp()
        except:
            return True  # 如果检查失败，视为过期

    def update_model_group(self, index):
        """更新当前模型组"""
        model_group = index + 1  # 1: 第一组, 2: 第二组
        self.current_prediction_group = model_group
        self.progress_label.setText(f"已选择模型组: {model_group}")

        # 更新可视化
        self.update_all_plots()

    def is_valid_region(self, region_folder):
        """检查区域是否是有效海洋区域"""
        if not os.path.exists(region_folder) or not os.listdir(region_folder):
            return False

        # 检查是否有数据文件（非全零）
        for file in os.listdir(region_folder):
            if file.endswith(".npy"):
                try:
                    file_path = os.path.join(region_folder, file)
                    data = np.load(file_path)
                    if np.any(data != 0):  # 非全零表示海洋区域
                        return True
                except Exception as e:
                    print(f"加载文件错误: {file_path} - {e}")

        return False

    def start_prediction(self):
        """启动全区域预测"""
        # 检查数据状态是否过期
        if self.is_data_status_outdated():
            self.progress_label.setText("数据状态可能已过期，正在刷新...")
            self.refresh_data_status()

        if not self.valid_regions:
            self.progress_label.setText("无有效区域可预测")
            return
        if not self.available_dates:
            self.progress_label.setText("无可用日期数据")
            return

        # 使用最新的日期
        prediction_date = self.available_dates[-1]
        self.progress_label.setText(f"使用最新日期: {prediction_date}")

        # 创建预测线程
        model_group = self.model_group_combo.currentIndex() + 1
        # 创建预测线程
        self.predict_thread = PredictionThread(
            self.output_dir,
            self.available_dates,  # 传递日期列表
            self.valid_regions,  # 传递区域列表
            model_group,
            self.region_model_dir_dts,  # 第一组模型目录
            self.region_model_dir_cop,  # 第二组模型目录
            MODEL_MODE,  # legacy（兼容已训练权重）/ fixed（修复版前向）
        )
        self.predict_thread.progress_signal.connect(self.update_progress)
        self.predict_thread.finished_signal.connect(lambda results, group: self.prediction_completed(results, group))
        self.predict_thread.failed_signal.connect(lambda msg, group: self.prediction_failed(msg, group))
        self.predict_thread.start()

        self.progress_label.setText("全区域预测进行中...")

    def update_progress(self, message):
        """更新进度状态"""
        self.progress_label.setText(message)

    def prediction_completed(self, full_results, model_group):
        """全区域预测完成 - 添加模型组参数"""
        if not full_results:
            # 双保险：正常流程下空结果会走 prediction_failed，这里防止误报成功
            self.prediction_failed("预测结果为空", model_group)
            return

        # 根据模型组存储结果
        if model_group == 1:
            self.complete_prediction_group1 = full_results
            # 重置模型组1的时间滑块
            self.time_slider_group1.setValue(1)
            self.time_label_group1.setText("1/7")
        else:
            self.complete_prediction_group2 = full_results
            # 重置模型组2的时间滑块
            self.time_slider_group2.setValue(1)
            self.time_label_group2.setText("1/7")

        # 更新当前显示的预测组
        self.current_prediction_group = model_group

        # 更新所有可视化
        self.update_all_plots()

        self.progress_label.setText(f"全区域预测完成! 有效区域: {len(self.valid_regions)}个")

    def prediction_failed(self, message, model_group):
        """预测失败：明确提示，不再伪装成「完成」。"""
        self.progress_label.setText(f"预测失败（模型组 {model_group}）: {message}")
        print(f"[预测失败] 模型组 {model_group}: {message}")

    def update_all_plots(self):
        """更新所有标签页的可视化"""
        # 根据当前模型组获取预测结果
        if self.current_prediction_group == 1:
            prediction_data = self.complete_prediction_group1
        else:
            prediction_data = self.complete_prediction_group2

        # 更新所有标签页
        for var in self.tab_canvases.keys():
            if var in prediction_data:
                # 传递当前模型组的时间索引
                if self.current_prediction_group == 1:
                    day_idx = self.time_slider_group1.value() - 1
                else:
                    day_idx = self.time_slider_group2.value() - 1

                self.update_plot(var, day_idx)

    def update_plot(self, variable, day_idx=None):
        """更新可视化 - 显示完整80×80图像"""
        # 根据当前模型组获取预测结果
        if self.current_prediction_group == 1:
            prediction_data = self.complete_prediction_group1
            # 使用模型组1的时间滑块值
            if day_idx is None:
                day_idx = self.time_slider_group1.value() - 1
        else:
            prediction_data = self.complete_prediction_group2
            # 使用模型组2的时间滑块值
            if day_idx is None:
                day_idx = self.time_slider_group2.value() - 1

        # 检查是否有预测结果
        if not prediction_data or variable not in prediction_data:
            return

        # 确保day_idx在有效范围内
        max_days = len(prediction_data[variable]) if prediction_data else 7
        if day_idx < 0:
            day_idx = 0
        elif day_idx >= max_days:
            day_idx = max_days - 1

        # 获取该变量该天的预测数据
        try:
            data = prediction_data[variable][day_idx]
        except IndexError:
            # 如果索引超出范围，使用最后一天的数据
            data = prediction_data[variable][-1]
            day_idx = len(prediction_data[variable]) - 1

        # 清除当前图表并绘制新数据
        fig = self.tab_canvases[variable]['fig']
        canvas = self.tab_canvases[variable]['canvas']

        fig.clear()

        # 根据变量类型选择合适的色彩映射
        colormaps = {
            'Sea Surface Temperature': 'coolwarm',  # 温度：冷色到暖色渐变
            'Sea Surface Salinity': 'viridis',  # 盐度：使用传统的蓝色到绿色渐变
            'Sea Surface Density': 'plasma',  # 密度：紫色到黄色渐变
            'Chlorophyll': 'YlGn',  # 叶绿素：黄色到绿色渐变
            'Dissolved Oxygen': 'RdBu_r',  # 溶解氧：红色到蓝色渐变
            'Primary Productivity': 'Greens'  # 初级生产力：绿色渐变
        }

        # 如果变量在预设映射中，使用特定配色；否则使用默认配色
        cmap = colormaps.get(variable, 'viridis')

        # 创建地理投影
        try:
            import cartopy.crs as ccrs
            import cartopy.feature as cfeature
            from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

            # 创建带地理投影的坐标轴
            crs = ccrs.PlateCarree()
            ax = fig.add_subplot(111, projection=crs)

            # 设置渤海区域 [min_lon, max_lon, min_lat, max_lat]
            ax.set_extent([117.5, 121.5, 37, 41], crs=crs)

            # 添加地理特征
            ax.add_feature(cfeature.LAND, color='beige')
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
            ax.add_feature(cfeature.OCEAN, alpha=0.3)
            ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.7)
            ax.add_feature(cfeature.RIVERS, alpha=0.5)

            # 添加网格线
            gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            gl.xlines = True
            gl.ylines = True
            gl.xformatter = LONGITUDE_FORMATTER
            gl.yformatter = LATITUDE_FORMATTER
            gl.xlabel_style = {'size': 8, 'color': 'black'}
            gl.ylabel_style = {'size': 8, 'color': 'black'}

            # 创建经纬度网格 - 修正纬度方向
            lon_min, lon_max = 117.5, 121.5
            lat_min, lat_max = 37, 41
            lon = np.linspace(lon_min, lon_max, 80)
            # 纬度从高到低排列（41到37）
            lat = np.linspace(lat_max, lat_min, 80)  # 从41到37递减
            lon_grid, lat_grid = np.meshgrid(lon, lat)

            # 处理数据：将0值设为NaN
            data = data.astype(float)
            data[data == 0] = np.nan

            # 计算海洋数据的范围（排除NaN）
            ocean_data = data[~np.isnan(data)]
            if ocean_data.size > 0:
                vmin = np.nanmin(ocean_data)
                vmax = np.nanmax(ocean_data)
            else:
                vmin = 0
                vmax = 1

            # 绘制数据 - 使用变量特定颜色
            img = ax.pcolormesh(lon_grid, lat_grid, data, transform=crs, cmap=cmap, vmin=vmin, vmax=vmax)
            cbar = fig.colorbar(img, ax=ax)

            # 添加单位标签到颜色条
            units = {
                'Sea Surface Temperature': 'K',
                'Sea Surface Salinity': 'PSU',
                'Sea Surface Density': 'kg/m³',
                'Chlorophyll': 'mg/m³',
                'Dissolved Oxygen': 'mmol/m³',
                'Primary Productivity': 'mg/m³/d'
            }
            if variable in units:
                cbar.set_label(f"{variable} ({units[variable]})")
            else:
                cbar.set_label(variable)
            ax.set_title(f"{variable} - day{day_idx + 1} (The number of valid regions: {len(self.valid_regions)})")

        except ImportError:
            # 如果cartopy不可用，使用普通绘图
            ax = fig.add_subplot(111)

            # 创建陆地掩码（值为0的区域）
            land_mask = (data == 0)

            # 应用陆地掩码
            masked_data = np.ma.masked_where(land_mask, data)

            # 计算海洋数据的范围（排除陆地）
            ocean_data = data[~land_mask]
            if ocean_data.size > 0:
                vmin = np.min(ocean_data)
                vmax = np.max(ocean_data)
            else:
                vmin = 0
                vmax = 1

            # 绘制完整80×80热图 - 使用变量特定颜色
            img = ax.imshow(masked_data, cmap=cmap, origin='upper', vmin=vmin, vmax=vmax)
            cbar = fig.colorbar(img, ax=ax)

            # 添加单位标签到颜色条
            units = {
                'Sea Surface Temperature': 'K',
                'Sea Surface Salinity': 'PSU',
                'Sea Surface Density': 'kg/m³',
                'Chlorophyll': 'mg/m³',
                'Dissolved Oxygen': 'mmol/m³',
                'Primary Productivity': 'mg/m³/d'
            }
            if variable in units:
                cbar.set_label(f"{variable} ({units[variable]})")
            else:
                cbar.set_label(variable)

            # 标记有效区域
            for region_id in self.valid_regions:
                i = region_id // 10
                j = region_id % 10
                start_x = j * 8 - 0.5
                start_y = i * 8 - 0.5
                rect = plt.Rectangle((start_x, start_y), 8, 8,
                                     fill=False, edgecolor='red', linewidth=0.5)
                ax.add_patch(rect)

            ax.set_title(f"{variable} - day{day_idx + 1} (The number of valid regions: {len(self.valid_regions)})")

        canvas.draw()

    def save_results(self):
        """保存预测结果"""
        # 根据当前模型组获取预测结果
        if self.current_prediction_group == 1:
            prediction_data = self.complete_prediction_group1
        else:
            prediction_data = self.complete_prediction_group2

        # 检查是否有预测结果
        if not prediction_data:
            self.progress_label.setText("无结果可保存")
            return

        # 选择保存目录
        save_dir = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if not save_dir:
            return

        try:
            # 创建保存目录
            os.makedirs(save_dir, exist_ok=True)

            # 保存每个变量的预测结果
            for var_name, days_data in prediction_data.items():
                # 创建变量目录
                var_dir = os.path.join(save_dir, var_name)
                os.makedirs(var_dir, exist_ok=True)

                # 保存7天的预测结果
                for day in range(7):
                    # 生成文件名
                    filename = f"{var_name}_day{day + 1}.npy"
                    file_path = os.path.join(var_dir, filename)

                    # 保存为NumPy文件
                    np.save(file_path, days_data[day])

            self.progress_label.setText(f"结果已保存至: {save_dir}")

        except Exception as e:
            self.progress_label.setText(f"保存失败: {str(e)}")

    def analyze_prediction_data(self):
        """分析预测数据并生成解释"""
        question = self.question_input.text().strip()
        if not question:
            self.analysis_result.setText("请输入问题")
            return

        # 获取分析组选择
        analysis_group = self.analysis_group_combo.currentIndex() + 1  # 1: 第一组, 2: 第二组, 3: 综合分析

        # 获取两组模型的预测数据
        prediction_data_group1 = self.complete_prediction_group1
        prediction_data_group2 = self.complete_prediction_group2

        # 检查是否有可用的预测数据
        if analysis_group == 1 and not prediction_data_group1:
            self.analysis_result.setText("没有可用的第一组预测数据")
            return
        elif analysis_group == 2 and not prediction_data_group2:
            self.analysis_result.setText("没有可用的第二组预测数据")
            return
        elif analysis_group == 3 and (not prediction_data_group1 or not prediction_data_group2):
            self.analysis_result.setText("没有完整的预测数据用于综合分析")
            return

        # 显示分析中状态
        if analysis_group == 1:
            self.analysis_result.setText("正在分析海表温度/盐度/密度数据...")
        elif analysis_group == 2:
            self.analysis_result.setText("正在分析叶绿素/溶解氧/初级生产力数据...")
        else:
            self.analysis_result.setText("正在综合分析两组模型数据...")

        # 创建分析线程
        self.analysis_thread = AnalysisThread(
            prediction_data_group1,
            prediction_data_group2,
            self.valid_regions,
            question,
            self.api_key,  # 使用固定的API密钥
            analysis_group
        )
        self.analysis_thread.result_signal.connect(self.display_analysis_result)
        self.analysis_thread.error_signal.connect(self.display_analysis_error)
        self.analysis_thread.start()

    def display_analysis_result(self, result):
        """显示分析结果"""
        self.analysis_result.setText(result)

    def display_analysis_error(self, error):
        """显示分析错误"""
        self.analysis_result.setText(f"分析失败: {error}")


class PredictionThread(QThread):
    progress_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(dict, int)  # 添加模型组参数
    failed_signal = pyqtSignal(str, int)     # 预测失败：(错误信息, 模型组)

    def __init__(self, output_dir, dates, regions, model_group=1,
                 region_model_dir_dts="./regions_models_DTS",
                 region_model_dir_cop="./regions_models_COP",
                 model_mode="legacy"):
        super().__init__()
        self.model_mode = model_mode
        self.failure_reason = ""
        self.output_dir = output_dir
        self.dates = dates
        self.regions = regions
        self.model_group = model_group
        self.combined_results = {}

        # 存储两个模型目录
        self.region_model_dir_dts = region_model_dir_dts
        self.region_model_dir_cop = region_model_dir_cop

    def run(self):
        """执行预测任务"""
        try:
            # 确定要加载的日期（最新21天）
            dates_to_load = self.dates[-21:] if len(self.dates) >= 21 else self.dates
            self.progress_signal.emit(f"加载日期: {dates_to_load}")

            # 根据模型组选择模型目录
            if self.model_group == 1:
                model_dir = self.region_model_dir_dts
            else:
                model_dir = self.region_model_dir_cop

            self.progress_signal.emit(f"使用模型目录: {model_dir}")

            # 遍历所有有效区域进行预测
            total_regions = len(self.regions)
            for idx, region_id in enumerate(self.regions):
                # 更新进度
                self.progress_signal.emit(f"预测区域 {region_id} ({idx + 1}/{total_regions})")

                # 执行区域预测
                self.run_region_prediction(region_id, dates_to_load, model_dir)

            # 发送完成信号
            self.progress_signal.emit(f"预测完成，结果变量: {list(self.combined_results.keys())}")

            # 空结果不等于成功：全部区域都失败时必须让界面知道
            if not self.combined_results:
                self.failed_signal.emit(
                    "所有区域均未产生预测结果，请检查模型文件与输入数据是否齐全", self.model_group
                )
                return

            self.finished_signal.emit(self.combined_results, self.model_group)

        except Exception as e:
            self.progress_signal.emit(f"线程错误: {str(e)}")
            import traceback
            traceback.print_exc()
            # 原实现失败时仍 emit 空 dict，界面会显示「全区域预测完成」，
            # 把失败伪装成成功。这里改为独立的失败信号。
            self.failed_signal.emit(str(e), self.model_group)

    def load_group1_data(self, dates, region_id):
        """加载第一组变量数据（温度、盐度、密度）"""
        data = {
            'analysed_sst_deta': [],  # 温度deta数据
            'sos_deta': [],  # 盐度deta数据
            'dos_vmd1': [],  # 密度VMD分量1
            'dos_vmd2': [],  # 密度VMD分量2
            'dos_vmd3': []  # 密度VMD分量3
        }

        # 计算区域文件夹名称 (i_j)
        i = region_id // 10
        j = region_id % 10
        region_folder_name = f"{i}_{j}"

        # 1. 加载温度deta数据（主目录损坏时自动回退到备份）
        base_folder = resolve_var_dir(self.output_dir, "analysed_sst", "step5_sliced", "deta")
        var_folder = os.path.join(base_folder, region_folder_name)
        if not self.load_var_data(var_folder, dates, 'analysed_sst_deta', data):
            self.progress_signal.emit("加载温度数据失败")
            return None

        # 2. 加载盐度deta数据
        base_folder = resolve_var_dir(self.output_dir, "sos", "step5_sliced", "deta")
        var_folder = os.path.join(base_folder, region_folder_name)
        if not self.load_var_data(var_folder, dates, 'sos_deta', data):
            self.progress_signal.emit("加载盐度数据失败")
            return None

        # 3. 加载密度VMD分量
        # 注意：VMD 目录下的文件名是 day_001.npy，**没有** vmd1_ 之类前缀。
        # 原实现传了 prefix="vmd1_"，导致永远匹配不到，再靠「取最后一个文件」
        # 的兜底逻辑才没崩——等于 21 天全部喂了同一个文件。
        for mode, key in ((1, 'dos_vmd1'), (2, 'dos_vmd2'), (3, 'dos_vmd3')):
            folder = resolve_var_dir(self.output_dir, "dos", "step5_sliced", "vmd",
                                     f"mode_{mode}", region_folder_name)
            if not self.load_var_data(folder, dates, key, data):
                self.progress_signal.emit(f"加载密度VMD分量{mode}失败")
                return None

        # 转换为NumPy数组
        for key in data:
            if key in data:  # 确保键存在
                # 堆叠所有天的数据
                data[key] = np.stack(data[key], axis=0)
                self.progress_signal.emit(f"变量 {key} 形状: {data[key].shape}")

        return data

    def load_group2_data(self, dates, region_id):
        """加载第二组变量数据（叶绿素、溶解氧、初级生产力）"""
        data = {
            'chl_deta': [],  # 叶绿素deta数据
            'o2_deta': [],  # 溶解氧deta数据
            'nppv_deta': []  # 初级生产力deta数据
        }

        # 计算区域文件夹名称 (i_j)
        i = region_id // 10
        j = region_id % 10
        region_folder_name = f"{i}_{j}"

        # 1. 加载叶绿素deta数据
        base_folder = resolve_var_dir(self.output_dir, "chl", "step5_sliced", "deta")
        var_folder = os.path.join(base_folder, region_folder_name)
        if not self.load_var_data(var_folder, dates, 'chl_deta', data):
            return None

        # 2. 加载溶解氧deta数据
        base_folder = resolve_var_dir(self.output_dir, "o2", "step5_sliced", "deta")
        var_folder = os.path.join(base_folder, region_folder_name)
        if not self.load_var_data(var_folder, dates, 'o2_deta', data):
            return None

        # 3. 加载初级生产力deta数据
        base_folder = resolve_var_dir(self.output_dir, "nppv", "step5_sliced", "deta")
        var_folder = os.path.join(base_folder, region_folder_name)
        if not self.load_var_data(var_folder, dates, 'nppv_deta', data):
            return None

        # 转换为NumPy数组
        for key in data:
            if key in data:  # 确保键存在
                data[key] = np.array(data[key])

        return data

    def load_var_data(self, folder, dates, var_name, data_dict, prefix=""):
        """加载特定变量的数据"""
        if not os.path.exists(folder):
            self.progress_signal.emit(f"错误: 无法找到 {var_name} 数据目录: {folder}")
            return False

        try:
            for date in dates:
                # 尝试两种文件名格式
                file_path1 = os.path.join(folder, f"{prefix}{date}.npy")
                file_path2 = os.path.join(folder, f"{prefix}day_{date}.npy")

                if os.path.exists(file_path1):
                    file_path = file_path1
                elif os.path.exists(file_path2):
                    file_path = file_path2
                else:
                    # 缺失日期必须显式失败。原实现用 sorted(all_files)[-1] 兜底，
                    # 会把字典序最大的文件反复当成任意缺失日期，导致 21 天输入
                    # 序列可能全部是同一个文件（静默数据污染，且不报错）。
                    self.progress_signal.emit(
                        f"错误: {var_name} 缺少日期 {date} 的数据（目录: {folder}）"
                    )
                    self.failure_reason = f"{var_name} 缺少 {date} 的数据"
                    return False

                # 加载numpy文件
                try:
                    array_data = np.load(file_path)
                    # 确保数据形状正确
                    if array_data.shape != (8, 8):
                        self.progress_signal.emit(
                            f"错误: 文件 {file_path} 形状为 {array_data.shape}，期望 (8,8)"
                        )
                        self.failure_reason = f"{var_name} 形状异常"
                        return False

                    data_dict[var_name].append(array_data)
                except Exception as e:
                    self.progress_signal.emit(f"加载文件错误: {file_path} - {e}")
                    self.failure_reason = f"{var_name} 文件读取失败"
                    return False

            return True

        except Exception as e:
            self.progress_signal.emit(f"加载 {var_name} 数据错误: {str(e)}")
            return False

    def run_region_prediction(self, region_id, dates, model_dir):
        """执行单个区域的预测，并将结果整合到combined_results中"""
        # 转换为网格位置
        i = region_id // 10
        j = region_id % 10
        region_str = f"{i}_{j}"

        # 减少进度更新频率
        total_regions = len(self.regions)
        current_idx = self.regions.index(region_id) + 1
        if current_idx % 5 == 0 or current_idx == total_regions:
            self.progress_signal.emit(f"处理区域 {current_idx}/{total_regions} ({region_str})")
        else:
            self.progress_signal.emit(f"处理区域 {current_idx}/{total_regions}")

        # 初始化预测结果容器
        region_results = {
            var: [] for var in (["Sea Surface Temperature", "Sea Surface Salinity", "Sea Surface Density"] if self.model_group == 1
                                else ["Chlorophyll", "Dissolved Oxygen", "Primary Productivity"])
        }

        # 加载模型
        model_path = os.path.join(model_dir, f"{region_str}.model")
        if os.path.exists(model_path):
            try:
                import torch

                device = resolve_device()

                if self.model_group == 1:
                    # 第一组模型：海表温度、盐度、密度
                    model = Model_DTS(region_str, mode=self.model_mode, device=str(device))
                else:
                    # 第二组模型：叶绿素、溶解氧、初级生产力
                    model = Model_COP(region_str, mode=self.model_mode, device=str(device))

                # 加载模型权重：显式 map_location，GPU 训练的权重也能在 CPU 上加载
                state_dict = torch_load_safe(model_path, device)

                # 提取STF_DFN子模型的状态字典（去除 "Model.model." 前缀）
                new_state_dict = {}
                for key, value in state_dict.items():
                    if key.startswith("Model.model."):
                        new_state_dict[key[12:]] = value
                    else:
                        new_state_dict[key] = value

                # 用 strict=False 加载，并显式报告不匹配情况，而不是静默成功
                missing, unexpected = model.model.load_state_dict(new_state_dict, strict=False)
                total_keys = len(model.model.state_dict())
                if len(missing) >= total_keys:
                    raise RuntimeError("权重键名与模型完全不匹配，请检查 checkpoint 格式")
                if missing:
                    self.progress_signal.emit(
                        f"警告: 区域 {region_id} 有 {len(missing)}/{total_keys} 个参数未从权重加载"
                    )
                if unexpected:
                    self.progress_signal.emit(
                        f"警告: 区域 {region_id} 的权重中有 {len(unexpected)} 个多余键被忽略"
                    )

                model.eval()  # 设置为评估模式
                self.progress_signal.emit(f"加载区域 {region_id} 模型成功（设备: {device}）")
            except Exception as e:
                self.progress_signal.emit(f"加载模型失败: {e}")
                import traceback
                traceback.print_exc()
                return
        else:
            self.progress_signal.emit(f"区域 {region_id} 模型不存在: {model_path}")
            return

        # 加载输入数据 - 需要21天的数据
        days_to_load = dates[-21:] if len(dates) >= 21 else dates

        if self.model_group == 1:
            data_dict = self.load_group1_data(days_to_load, region_id)
        else:
            data_dict = self.load_group2_data(days_to_load, region_id)

        if not data_dict:
            self.progress_signal.emit(f"无法加载区域 {region_id} 的数据")
            return
        else:
            self.progress_signal.emit(f"区域 {region_id} 数据加载完成")

        # 转换为PyTorch张量（设备由 resolve_device 决定，无 GPU 时自动走 CPU）
        import torch

        device = resolve_device()

        # 根据模型组准备输入
        if self.model_group == 1:
            # 第一组变量：温度、盐度、密度VMD分量
            sst_tensor = torch.from_numpy(data_dict['analysed_sst_deta']).float().unsqueeze(0).to(device)
            sos_tensor = torch.from_numpy(data_dict['sos_deta']).float().unsqueeze(0).to(device)
            vmd1_tensor = torch.from_numpy(data_dict['dos_vmd1']).float().unsqueeze(0).to(device)
            vmd2_tensor = torch.from_numpy(data_dict['dos_vmd2']).float().unsqueeze(0).to(device)
            vmd3_tensor = torch.from_numpy(data_dict['dos_vmd3']).float().unsqueeze(0).to(device)

            model_input = (vmd1_tensor, vmd2_tensor, vmd3_tensor, sst_tensor, sos_tensor)
        else:
            # 第二组变量：叶绿素、溶解氧、初级生产力
            chl_tensor = torch.from_numpy(data_dict['chl_deta']).float().unsqueeze(0).to(device)
            o2_tensor = torch.from_numpy(data_dict['o2_deta']).float().unsqueeze(0).to(device)
            nppv_tensor = torch.from_numpy(data_dict['nppv_deta']).float().unsqueeze(0).to(device)

            model_input = (chl_tensor, o2_tensor, nppv_tensor)

        # 进行预测
        with torch.no_grad():
            predictions = model(*model_input)

        # 处理预测结果
        if self.model_group == 1:
            # 预测结果: (海表密度, 海表温度, 海表盐度)
            density_pred, temp_pred, salt_pred = predictions

            # 提取7天预测结果
            for day in range(7):
                region_results['Sea Surface Density'].append(density_pred[0, day].cpu().numpy())
                region_results['Sea Surface Temperature'].append(temp_pred[0, day].cpu().numpy())
                region_results['Sea Surface Salinity'].append(salt_pred[0, day].cpu().numpy())
        else:
            # 预测结果: (叶绿素, 溶解氧, 初级生产力)
            chl_pred, o2_pred, pp_pred = predictions

            for day in range(7):
                region_results['Chlorophyll'].append(chl_pred[0, day].cpu().numpy())
                region_results['Dissolved Oxygen'].append(o2_pred[0, day].cpu().numpy())
                region_results['Primary Productivity'].append(pp_pred[0, day].cpu().numpy())

        # 将区域结果整合到完整结果中
        for var_name, days_data in region_results.items():
            if var_name not in self.combined_results:
                # 初始化：80x80，7天的容器
                self.combined_results[var_name] = np.zeros((7, 80, 80))

            # 在全局网格中的位置
            start_i = i * 8
            start_j = j * 8

            # 将区域结果填充到完整网格中
            for day in range(7):
                # 获取该天的区域预测
                region_pred = days_data[day]

                # 确保预测形状正确
                if region_pred.shape != (8, 8):
                    region_pred = np.zeros((8, 8))

                # 在80x80网格中定位该区域
                self.combined_results[var_name][day,
                start_i:start_i + 8,
                start_j:start_j + 8] = region_pred

        self.progress_signal.emit(f"区域 {region_id} 结果整合完成")


class AnalysisThread(QThread):
    result_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)
    # 添加单位字典
    UNITS = {
        'Sea Surface Temperature': 'K',
        'Sea Surface Salinity': 'PSU',
        'Sea Surface Density': 'kg/m³',
        'Chlorophyll': 'mg/m³',
        'Dissolved Oxygen': 'mmol/m³',
        'Primary Productivity': 'mg/m³/d'
    }

    def __init__(self, prediction_data_group1, prediction_data_group2, valid_regions, question, api_key,
                 analysis_group):
        super().__init__()
        self.prediction_data_group1 = prediction_data_group1
        self.prediction_data_group2 = prediction_data_group2
        self.valid_regions = valid_regions
        self.question = question
        self.api_key = api_key
        self.analysis_group = analysis_group  # 1: 第一组, 2: 第二组, 3: 综合分析

    def run(self):
        """执行数据分析任务"""
        try:
            # 根据分析组选择数据
            if self.analysis_group == 1:  # 只分析第一组
                data_summary = self.prepare_data_summary(self.prediction_data_group1, "海表温度/盐度/密度")
            elif self.analysis_group == 2:  # 只分析第二组
                data_summary = self.prepare_data_summary(self.prediction_data_group2, "叶绿素/溶解氧/初级生产力")
            else:  # 综合分析
                data_summary = {
                    "group1": self.prepare_data_summary(self.prediction_data_group1, "海表温度/盐度/密度"),
                    "group2": self.prepare_data_summary(self.prediction_data_group2, "叶绿素/溶解氧/初级生产力")
                }

            # 构造提示词
            prompt = self.construct_prompt(data_summary)

            # 调用大语言模型API
            response = self.call_llm_api(prompt)

            # 发送结果
            self.result_signal.emit(response)
        except Exception as e:
            self.error_signal.emit(str(e))

    def prepare_data_summary(self, prediction_data, group_name):
        """准备数据摘要供大模型分析"""
        if not prediction_data:
            return {
                "group_name": group_name,
                "variables": {},
                "message": "无可用预测数据"
            }

        summary = {
            "group_name": group_name,
            "variables": {},
            "regions_count": len(self.valid_regions)
        }

        # 为每个变量准备摘要
        for var, days_data in prediction_data.items():
            # 计算7天的平均值 - 只计算有效海洋区域
            avg_values = []
            for day_data in days_data:
                # 创建数据的副本
                data_copy = day_data.copy().astype(float)

                # 将0值设为NaN（表示陆地）
                data_copy[data_copy == 0] = np.nan

                # 只计算有效海洋区域（非陆地）
                # 创建有效区域掩码
                valid_mask = np.zeros_like(data_copy, dtype=bool)

                # 标记所有有效区域
                for region_id in self.valid_regions:
                    i = region_id // 10
                    j = region_id % 10
                    valid_mask[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8] = True

                # 提取有效区域数据
                valid_data = data_copy[valid_mask]

                # 计算平均值（排除NaN值）
                if np.any(~np.isnan(valid_data)):
                    avg_values.append(np.nanmean(valid_data))
                else:
                    avg_values.append(0)

            # 计算变化趋势
            trend = "稳定"
            if len(avg_values) >= 2:
                diff = avg_values[-1] - avg_values[0]
                if diff > 0:
                    trend = "上升"
                elif diff < 0:
                    trend = "下降"

            # 计算变化百分比
            change_percent = 0
            if len(avg_values) >= 2 and avg_values[0] != 0:
                change_percent = (avg_values[-1] - avg_values[0]) / abs(avg_values[0]) * 100

            # 添加变量摘要
            summary["variables"][var] = {
                "average_values": avg_values,
                "trend": trend,
                "change_percent": change_percent
            }

        return summary

    def construct_prompt(self, data_summary):
        """构造提示词"""
        # 如果选择综合分析
        if self.analysis_group == 3:
            return self.construct_comprehensive_prompt(data_summary)

        # 单组分析
        prompt = f"""
你是一位海洋数据分析专家，请根据以下预测数据摘要回答用户的问题。
数据来自渤海区域，包含{data_summary['regions_count']}个有效海洋区域，预测时间为7天。

数据摘要（{data_summary['group_name']}）：
"""
        # 添加变量摘要（带单位）
        for var, info in data_summary["variables"].items():
            # 获取单位
            unit = self.UNITS.get(var, '')
            display_var = f"{var} ({unit})" if unit else var

            prompt += f"""
- {display_var}:
  7天平均值: {', '.join([f'{v:.2f}' for v in info['average_values']])}
  整体趋势: {info['trend']} ({info['change_percent']:.1f}%)
"""

        # 添加用户问题
        prompt += f"""
用户问题: {self.question}

请用专业但易懂的语言回答，分析可能的现象和原因，给出科学解释。
"""
        return prompt

    def construct_comprehensive_prompt(self, data_summary):
        """构造综合分析提示词"""
        prompt = f"""
你是一位海洋数据分析专家，请根据以下两组预测数据摘要回答用户的问题。
数据来自渤海区域，包含{data_summary['group1']['regions_count']}个有效海洋区域，预测时间为7天。

第一组数据摘要（海表温度/盐度/密度）：
"""
        # 添加第一组变量摘要（带单位）
        for var, info in data_summary['group1']["variables"].items():
            # 获取单位
            unit = self.UNITS.get(var, '')
            display_var = f"{var} ({unit})" if unit else var

            prompt += f"""
- {display_var}:
  7天平均值: {', '.join([f'{v:.2f}' for v in info['average_values']])}
  整体趋势: {info['trend']} ({info['change_percent']:.1f}%)
"""

        prompt += f"""
第二组数据摘要（叶绿素/溶解氧/初级生产力）：
"""
        # 添加第二组变量摘要（带单位）
        for var, info in data_summary['group2']["variables"].items():
            # 获取单位
            unit = self.UNITS.get(var, '')
            display_var = f"{var} ({unit})" if unit else var

            prompt += f"""
- {display_var}:
  7天平均值: {', '.join([f'{v:.2f}' for v in info['average_values']])}
  整体趋势: {info['trend']} ({info['change_percent']:.1f}%)
"""

        # 添加用户问题
        prompt += f"""
用户问题: {self.question}

请用专业但易懂的语言回答，分析可能的现象和原因，给出科学解释。
注意：两组数据分别描述海洋物理性质和生物化学性质，请分别分析并解释它们之间的关系。
"""
        return prompt

    def call_llm_api(self, prompt):
        """调用大语言模型API"""
        try:
            import requests
            import json

            url = "https://api.deepseek.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            payload = {
                "model": "deepseek-chat",
                "messages": [
                    {"role": "system", "content": "你是一位海洋数据分析专家，擅长解释海洋数据变化趋势和现象。"},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 1.0,
                "max_tokens": 1000
            }

            response = requests.post(url, headers=headers, data=json.dumps(payload))
            response_data = response.json()

            if response.status_code == 200:
                return response_data["choices"][0]["message"]["content"]
            else:
                error_msg = f"API错误: {response.status_code}"
                if "error" in response_data:
                    error_msg += f" - {response_data['error']['message']}"
                raise Exception(error_msg)
        except Exception as e:
            raise Exception(f"API调用失败: {str(e)}")