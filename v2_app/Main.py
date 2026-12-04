import os as _os
import sys as _sys

# ---------------------------------------------------------------------------
# v2.0 运行壳：复用 forecast_system 里的后端模块，避免两份代码漂移
#   - 把 forecast_system 加入模块搜索路径（模型、AI、主题、闪屏都在那里）
#   - 切到该目录，因为模型内部使用相对路径读取 processed_data / land_mask
# ---------------------------------------------------------------------------
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "forecast_system"))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
_os.chdir(_ROOT)

import os
import sys
import shutil
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
                             QGroupBox, QLabel, QComboBox, QPushButton, QDateEdit, QLineEdit, QDoubleSpinBox,
                             QCheckBox, QCompleter, QTreeView, QFileDialog, QMessageBox, QProgressBar, QGridLayout,
                             QSplitter, QSlider, QTextEdit, QAction, QListWidget, QTreeWidget, QListWidgetItem, QFrame,
                             QScrollArea, QDockWidget, QDialog, QDialogButtonBox, QFormLayout, QSplashScreen)
from PyQt5.QtCore import Qt, QDate, QThread, pyqtSignal, QTimer, QSize, QRect
from PyQt5.QtGui import QStandardItemModel, QStandardItem, QIcon, QFont, QPixmap, QPainter, QColor, QPen, QLinearGradient, QPainterPath
import datetime
import math
import time
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from vmdpy import VMD
from scipy.interpolate import interp1d
from model_prediction_widget import ModelPredictionWidget

# 大模型分析面板（可在导入失败时降级，不影响主程序）
try:
    from llm.chat_widget import AIAssistantDock

    AI_AVAILABLE = True
except Exception as _ai_err:  # noqa: BLE001
    AIAssistantDock = None
    AI_AVAILABLE = False
    print(f"提示: AI 分析面板未启用（{_ai_err}）")

plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

try:
    import copernicusmarine

    print("Copernicus Marine 库导入成功")
    CMAvailable = True
except ImportError:
    print("警告: Copernicus Marine 库未安装")
    CMAvailable = False


class CredentialsDialog(QDialog):
    """登录凭据输入对话框 - 深色字体版本"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Copernicus Marine 登录")

        # 设置对话框样式 - 深色字体
        self.setStyleSheet("""
            QDialog {
                background-color: #f0f0f0;  /* 浅灰色背景 */
            }
            QLabel {
                color: #333333;  /* 深灰色字体 */
            }
            QLineEdit {
                color: #000000;  /* 黑色字体 */
                background-color: #ffffff;  /* 白色背景 */
                border: 1px solid #cccccc;
                border-radius: 4px;
                padding: 4px;
            }
            QCheckBox {
                color: #333333;  /* 深灰色字体 */
            }
            QPushButton {
                color: #333333;  /* 深灰色字体 */
                background-color: #e0e0e0;
                border: 1px solid #cccccc;
                border-radius: 4px;
                padding: 4px 8px;
            }
            QPushButton:hover {
                background-color: #d0d0d0;
            }
        """)

        layout = QVBoxLayout(self)

        form_layout = QFormLayout()

        # 用户名输入框
        self.user_edit = QLineEdit()
        self.user_edit.setPlaceholderText("输入您的 Copernicus Marine 用户名")
        form_layout.addRow(QLabel("用户名:"), self.user_edit)

        # 密码输入框
        self.pass_edit = QLineEdit()
        self.pass_edit.setPlaceholderText("输入您的密码")
        self.pass_edit.setEchoMode(QLineEdit.Password)
        form_layout.addRow(QLabel("密码:"), self.pass_edit)

        layout.addLayout(form_layout)

        # 添加注册链接 - 保持蓝色链接
        register_label = QLabel(
            '<a href="https://marine.copernicus.eu/auth/login" style="color: #0066cc;">还没有账户？点击注册</a>')
        register_label.setOpenExternalLinks(True)
        layout.addWidget(register_label)

        # 记住登录信息复选框
        self.remember_check = QCheckBox("记住我的登录信息")
        self.remember_check.setChecked(True)
        layout.addWidget(self.remember_check)

        # 按钮框
        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def get_credentials(self):
        """获取用户输入的凭据"""
        return self.user_edit.text(), self.pass_edit.text()

    def remember_credentials(self):
        """是否记住凭据"""
        return self.remember_check.isChecked()


class MarineMapCanvas(FigureCanvas):
    def __init__(self, parent=None, width=10, height=8, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        super().__init__(fig)
        self.setParent(parent)
        self.axes = None
        self.crs = ccrs.PlateCarree()
        self.current_point = None  # 存储当前选择的点坐标

    def plot_spatial(self, dataset, variable, time_index=0, realtime_data=None, realtime_time=None):
        if not dataset or variable not in dataset.data_vars:
            return

        self.figure.clear()

        # 创建一个带地理投影的坐标轴
        ax = self.figure.add_subplot(111, projection=self.crs)

        # 设置渤海区域 [min_lon, max_lon, min_lat, max_lat]
        ax.set_extent([117.5, 121.5, 37, 41], crs=self.crs)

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

        # ========== 添加实时数据处理 ==========
        lat_min, lat_max = 37, 41
        lon_min, lon_max = 117.5, 121.5

        if realtime_data is not None and realtime_time is not None:
            # 使用实时数据
            # 创建数据数组
            data_array = realtime_data
            lat = np.linspace(lat_min, lat_max, realtime_data.shape[0])
            lon = np.linspace(lon_min, lon_max, realtime_data.shape[1])

            # 设置标题为实时监测
            title = f"{self.get_variable_name(dataset, variable)} - Realtime Monitor"
            title += f"\nTime: {realtime_time.strftime('%Y-%m-%d %H:%M')}"
        else:
            # 使用历史数据
            # 绘制变量数据
            da = dataset[variable]

            # 处理时间和深度维度
            plot_da = da
            if 'time' in da.dims:
                # 确保时间维度正确选择并可能移除
                if da.sizes['time'] > time_index:
                    plot_da = da.isel(time=time_index).squeeze()
                else:
                    plot_da = da.isel(time=0).squeeze()

            if 'depth' in da.dims and 'depth' in plot_da.dims:
                # 确保深度维度正确选择并可能移除
                plot_da = plot_da.sel(depth=0, method='nearest').squeeze()

            # 重新排列维度，确保纬度在前，经度在后
            if 'latitude' in plot_da.dims and 'longitude' in plot_da.dims:
                plot_da = plot_da.transpose('latitude', 'longitude')
            elif 'lat' in plot_da.dims and 'lon' in plot_da.dims:
                plot_da = plot_da.transpose('lat', 'lon')

            # 移除单维度的坐标变量
            for dim in plot_da.dims:
                if plot_da.sizes[dim] == 1:
                    plot_da = plot_da.squeeze(dim=dim)

            # 使用历史数据
            data_array = plot_da.values

            # 获取坐标
            if 'latitude' in plot_da.dims and 'longitude' in plot_da.dims:
                lat = plot_da.latitude.values
                lon = plot_da.longitude.values
            elif 'lat' in plot_da.dims and 'lon' in plot_da.dims:
                lat = plot_da.lat.values
                lon = plot_da.lon.values
            else:
                # 没有坐标信息时使用默认网格
                lat = np.linspace(lat_min, lat_max, data_array.shape[0])
                lon = np.linspace(lon_min, lon_max, data_array.shape[1])

            # 构建标题
            title = f"{self.get_variable_name(dataset, variable)}"
            if 'time' in da.dims:
                try:
                    time_val = da.time.values[time_index]
                    title += f"\nTime: {np.datetime_as_string(time_val, unit='D')}"
                except:
                    pass
        # ========== 结束添加 ==========

        # 根据维度自动选择绘图方式
        try:
            # 创建网格
            lon_grid, lat_grid = np.meshgrid(lon, lat)

            # 使用 pcolormesh 绘制
            mesh = ax.pcolormesh(
                lon_grid,
                lat_grid,
                data_array,
                cmap='jet',
                transform=self.crs
            )

            # 添加颜色条
            cbar = self.figure.colorbar(mesh, ax=ax)
            cbar.set_label(self.get_variable_unit(dataset, variable))
        except Exception as e:
            # 处理绘图错误
            print(f"绘图错误: {str(e)}")
            ax.text(0.5, 0.5, f"无法绘制变量: {variable}\n{str(e)}",
                    transform=ax.transAxes, ha='center', va='center')

        # ========== 修改点值标注 ==========
        # 如果有当前选择的点，标注出来
        if self.current_point:
            lon, lat = self.current_point

            # 使用更高的 zorder 确保标注在最上层
            ax.plot(lon, lat, 'ro', markersize=8, transform=self.crs, zorder=20)  # 提高 zorder

            # 实时监测模式下显示实时值
            if realtime_data is not None and realtime_time is not None:
                # 计算最近网格点
                lat_coords = np.linspace(37, 41, realtime_data.shape[0])
                lon_coords = np.linspace(117.5, 121.5, realtime_data.shape[1])
                lat_idx = np.abs(lat_coords - lat).argmin()
                lon_idx = np.abs(lon_coords - lon).argmin()

                # 获取实时值
                value = realtime_data[lat_idx, lon_idx]

                # 添加数值标注 - 使用高 zorder 和半透明背景
                # 调整位置避免遮挡
                text_x = lon + 0.05
                text_y = lat + 0.05

                # 确保位置在视图范围内
                if text_x > 121.5:
                    text_x = lon - 0.15
                if text_y > 41:
                    text_y = lat - 0.15

                # 创建文本对象并设置高 zorder
                text = ax.text(
                    text_x, text_y,
                    f"Realtime Value: {value:.2f}\nPosition: {lat:.3f}°N, {lon:.3f}°E",
                    transform=self.crs,
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'),
                    zorder=30  # 最高绘制顺序
                )

                # 设置文本对象为最上层
                text.set_zorder(30)

        # 设置标题
        ax.set_title(title, fontsize=10)

        # 添加版权信息
        ax.text(0.99, 0.01, "© Copernicus Marine Service Data",
                transform=ax.transAxes, fontsize=7,
                horizontalalignment='right', verticalalignment='bottom',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        self.axes = ax
        self.draw()

    def plot_timeseries(self, dataset, variable, point_coords, realtime_value=None, realtime_time=None):
        """绘制时间序列视图 - 支持实时数据点"""
        if not dataset or variable not in dataset.data_vars:
            return

        self.figure.clear()
        da = dataset[variable]

        if 'time' not in da.dims:
            ax = self.figure.add_subplot(111)
            ax.text(0.5, 0.5, f"变量{variable}没有时间维度",
                    horizontalalignment='center', verticalalignment='center',
                    transform=ax.transAxes)
            self.draw()
            return

        ax = self.figure.add_subplot(111)

        try:
            # 查找经纬度维度
            spatial_dims = []
            for dim in da.dims:
                if dim in ['longitude', 'latitude', 'lon', 'lat']:
                    spatial_dims.append(dim)

            # 查找深度维度
            depth_dim = None
            for dim in da.dims:
                if dim in ['depth', 'z']:
                    depth_dim = dim
                    break

            # 提取时间序列
            if spatial_dims:
                # 设置空间选择器
                selectors = {}
                if 'longitude' in spatial_dims and 'latitude' in spatial_dims:
                    selectors['longitude'] = point_coords[0]
                    selectors['latitude'] = point_coords[1]
                    title = f"Position: ({point_coords[0]:.2f}°E, {point_coords[1]:.2f}°N)"
                elif 'lon' in spatial_dims and 'lat' in spatial_dims:
                    selectors['lon'] = point_coords[0]
                    selectors['lat'] = point_coords[1]
                    title = f"Position: ({point_coords[0]:.2f}°E, {point_coords[1]:.2f}°N)"

                # 如果有深度维度，选择最接近0的深度（表层）
                if depth_dim is not None:
                    # 尝试选择深度0或最接近0的值
                    try:
                        # 先尝试选择深度=0
                        ts = da.sel(**selectors, depth=0, method='nearest').squeeze()
                    except:
                        # 如果失败，选择最接近0的值
                        depth_values = da[depth_dim].values
                        closest_depth = depth_values[np.abs(depth_values - 0).argmin()]
                        ts = da.sel(**selectors, **{depth_dim: closest_depth}, method='nearest').squeeze()
                else:
                    # 没有深度维度
                    ts = da.sel(**selectors, method='nearest').squeeze()
            else:
                # 没有空间维度，直接使用平均值
                ts = da.mean(dim=[dim for dim in da.dims if dim != 'time'])
                title = "Average value"

            # 检查是否成功获取时间序列
            if 'time' not in ts.dims:
                ax.text(0.5, 0.5, "无法获取时间序列数据",
                        horizontalalignment='center', verticalalignment='center',
                        transform=ax.transAxes)
                self.draw()
                return

            # 确保数据是一维的（只有时间维度）
            if len(ts.dims) > 1:
                # 如果有多个维度，尝试选择第一个（除了时间维度外）
                non_time_dims = [dim for dim in ts.dims if dim != 'time']
                ts = ts.isel({dim: 0 for dim in non_time_dims}, drop=True)

            # 只绘制时间序列点
            ax.plot(ts.time.values, ts.values, 'o-', markersize=3, linewidth=1, label='History Value')

            # ========== 添加实时数据点支持 ==========
            if realtime_value is not None and realtime_time is not None:
                # 添加实时数据点
                ax.plot([realtime_time], [realtime_value], 'ro', markersize=8, label='Realtime Value')

                # 添加数值标注
                ax.annotate(f'Realtime Value: {realtime_value:.2f}',
                            xy=(realtime_time, realtime_value),
                            xytext=(realtime_time, realtime_value + 0.1 * np.ptp(ts.values)),
                            arrowprops=dict(facecolor='black', shrink=0.05),
                            horizontalalignment='center',
                            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))
            # ========== 结束添加 ==========

            # 高亮最近的历史数据点
            if len(ts) > 0:
                last_point = ts.values[-1]
                last_time = ts.time.values[-1]
                ax.plot(last_time, last_point, 'ro', markersize=6)

            # 设置标题和标签
            ax.set_title(f"{self.get_variable_name(dataset, variable)}\n{title}")
            ax.set_ylabel(self.get_variable_unit(dataset, variable))
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='x', rotation=45)

            # 添加图例
            ax.legend(loc='best')

        except Exception as e:
            import traceback
            print(f"时间序列绘图错误: {str(e)}")
            print(traceback.format_exc())
            ax.text(0.5, 0.5, f"无法绘制时间序列\n{str(e)}",
                    transform=ax.transAxes, ha='center', va='center')

        self.draw()

    def get_variable_name(self, dataset, var):
        """根据我们的DATASETS配置获取变量友好名称"""
        if hasattr(dataset, 'attrs') and 'source' in dataset.attrs:
            source = dataset.attrs['source']
            for ds_info in MarineApp.DATASETS.values():
                if ds_info['id'] == source:
                    return ds_info['descriptions'].get(var, var)
        return var

    def get_variable_unit(self, dataset, var):
        """获取变量单位"""
        da = dataset[var]
        if 'units' in da.attrs:
            return da.attrs['units']
        return ''

    def set_current_point(self, lon, lat):
        """设置当前选择的点坐标"""
        self.current_point = (lon, lat)


class DatasetManager:
    def __init__(self):
        self.datasets = {}  # {name: (xarray.Dataset, metadata)}
        self.current_dataset = None

    def add_dataset(self, file_path, dataset_name=None):
        """添加新的数据集"""
        if not dataset_name:
            dataset_name = os.path.basename(file_path)

        try:
            ds = xr.open_dataset(file_path)

            # 添加元数据
            metadata = {
                'file_path': file_path,
                'original_name': os.path.basename(file_path),  # 添加原始文件名
                'load_time': datetime.datetime.now(),
                'size': os.path.getsize(file_path),
                'variables': list(ds.data_vars.keys()),
                'dimensions': dict(ds.dims),
                'source': ds.attrs.get('source', 'unknown')
            }

            self.datasets[dataset_name] = (ds, metadata)
            return True, dataset_name
        except Exception as e:
            return False, str(e)

    def remove_dataset(self, dataset_name):
        """移除数据集"""
        if dataset_name in self.datasets:
            del self.datasets[dataset_name]
            if self.current_dataset == dataset_name:
                self.current_dataset = None
            return True
        return False

    def get_dataset(self, dataset_name):
        """获取数据集"""
        if dataset_name in self.datasets:
            return self.datasets[dataset_name][0]
        return None

    def get_metadata(self, dataset_name):
        """获取数据集元数据"""
        if dataset_name in self.datasets:
            return self.datasets[dataset_name][1]
        return None

    def get_variables(self, dataset_name):
        """获取数据集中的变量列表"""
        if dataset_name in self.datasets:
            return self.datasets[dataset_name][1]['variables']
        return []

    def list_datasets(self):
        """获取所有数据集名称"""
        return list(self.datasets.keys())



class DownloadWorker(QThread):
    progress = pyqtSignal(int, str)  # (进度百分比, 当前操作信息)
    finished = pyqtSignal(list)  # 下载完成的文件路径列表
    error = pyqtSignal(str)  # 错误信息
    credentials_required = pyqtSignal()  # 需要用户提供凭据的信号

    def __init__(self, dataset_id, variables, time_range, bbox, output_dir, filename_format=None, parent=None):
        super().__init__(parent)
        self.dataset_id = dataset_id
        self.variables = variables
        self.time_range = time_range
        self.bbox = bbox
        self.output_dir = output_dir
        self.filename_format = filename_format  # 添加文件名格式参数
        self.canceled = False
        self.username = None
        self.password = None
        self.remember_credentials = True

    def set_credentials(self, username, password, remember=True):
        """设置登录凭据"""
        self.username = username
        self.password = password
        self.remember_credentials = remember

    def run(self):
        try:
            min_lon, max_lon, min_lat, max_lat = self.bbox
            self.progress.emit(0, "初始化下载...")

            # 创建输出目录
            os.makedirs(self.output_dir, exist_ok=True)

            # 生成文件名 - 支持自定义格式
            start_date = self.time_range[0]
            end_date = self.time_range[1]

            if self.filename_format:
                # 使用用户自定义格式
                filename = self.filename_format.format(
                    dataset=self.dataset_id,
                    start_date=start_date.toString("yyyyMMdd"),
                    end_date=end_date.toString("yyyyMMdd"),
                    variables="_".join(self.variables),
                    min_lon=self.bbox[0],
                    max_lon=self.bbox[1],
                    min_lat=self.bbox[2],
                    max_lat=self.bbox[3]
                )
            else:
                # 默认文件名格式
                start_str = start_date.toString("yyyyMMdd")
                end_str = end_date.toString("yyyyMMdd")
                filename = f"{self.dataset_id}_{start_str}_{end_str}.nc"

            output_path = os.path.join(self.output_dir, filename)

            self.progress.emit(5, "验证凭据...")

            # 首先检查是否已有凭据
            if self.username and self.password:
                self.progress.emit(10, "使用提供的凭据...")
            else:
                # 尝试从父窗口获取保存的凭据
                if hasattr(self.parent(), 'username') and hasattr(self.parent(), 'password'):
                    if self.parent().username and self.parent().password:
                        self.username = self.parent().username
                        self.password = self.parent().password
                        self.remember_credentials = self.parent().remember_credentials
                        self.progress.emit(10, "使用保存的凭据...")

            # 如果仍然没有凭据，则尝试从环境变量或请求用户输入
            if not self.username or not self.password:
                # 尝试从环境变量加载
                username = os.environ.get('COPERNICUS_USERNAME')
                password = os.environ.get('COPERNICUS_PASSWORD')

                if username and password:
                    self.username = username
                    self.password = password
                    self.progress.emit(10, "使用环境变量中的凭据...")
                else:
                    # 请求用户输入凭据
                    self.progress.emit(10, "需要用户输入凭据...")
                    self.credentials_required.emit()
                    # 等待用户输入
                    while not self.username or not self.password:
                        if self.canceled:
                            self.progress.emit(0, "下载已取消")
                            return
                        QThread.msleep(100)

            # 使用凭据
            if self.username and self.password:
                self.progress.emit(15, "已设置登录凭据...")
                self.progress.emit(20, "凭据验证通过!")

            self.progress.emit(25, "准备下载参数...")
            self.progress.emit(30, f"数据集: {self.dataset_id}")
            self.progress.emit(35, f"变量: {', '.join(self.variables)}")
            self.progress.emit(40,
                               f"时间范围: {self.time_range[0].toString('yyyy-MM-dd')} 至 {self.time_range[1].toString('yyyy-MM-dd')}")
            self.progress.emit(45, f"空间范围: 经度 [{min_lon}, {max_lon}], 纬度 [{min_lat}, {max_lat}]")

            # 执行下载
            try:
                import copernicusmarine

                # 构建下载参数 - 显式传递 username 和 password
                subset_parameters = {
                    "dataset_id": self.dataset_id,
                    "variables": self.variables,
                    "minimum_longitude": min_lon,
                    "maximum_longitude": max_lon,
                    "minimum_latitude": min_lat,
                    "maximum_latitude": max_lat,
                    "start_datetime": self.time_range[0].toString('yyyy-MM-dd'),
                    "end_datetime": self.time_range[1].toString('yyyy-MM-dd'),
                    "username": self.username,  # 显式传递用户名
                    "password": self.password,  # 显式传递密码
                }

                self.progress.emit(50, "启动下载...")

                # 使用open_dataset方法获取数据集
                ds = copernicusmarine.open_dataset(**subset_parameters)

                # 保存数据集到文件
                self.progress.emit(85, "保存数据集...")
                ds.to_netcdf(output_path)

                self.progress.emit(95, "检查下载文件...")
                if os.path.exists(output_path):
                    self.progress.emit(100, "下载完成!")
                    self.finished.emit([output_path])
                else:
                    self.error.emit("文件下载失败")
            except Exception as e:
                self.error.emit(f"下载失败: {str(e)}")

        except Exception as e:
            self.error.emit(f"处理过程中发生错误: {str(e)}")

    def cancel(self):
        self.canceled = True
        self.progress.emit(0, "正在取消下载...")


class MarineApp(QMainWindow):
    DATASETS = {
        # OSTIA全球海表温度和冰分析数据集 (2008-2026)
        "海表温度（2008-2026）": {
            "id": "METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2",
            "core_variables": ["analysed_sst"],
            "other_variables": ["analysis_error", "mask"],
            "descriptions": {
                "analysed_sst": "海表温度(K)",
                "analysis_error": "反演误差(K)",
                "mask": "掩膜"
            },
            "time_range": {"start": QDate.currentDate().addDays(-21), "end": QDate.currentDate().addDays(-1)},
            "icon": "🌡️"
        },

        # 多观测全球海洋海表盐度和密度数据集 (1993-2023)
        "海表盐度/密度(1993-2023)": {
            "id": "cmems_obs-mob_glo_phy-sss_my_multi_P1D",
            "core_variables": ["sos", "dos"],
            "other_variables": ["sos_error", "dos_error", "sea_ice_fraction"],
            "descriptions": {
                "sos": "海表盐度(PSU)",
                "dos": "海表密度(kg/m³)",
                "sos_error": "盐度误差(PSU)",
                "dos_error": "密度误差(kg/m³)",
                "sea_ice_fraction": "海冰分数(%)"
            },
            "time_range": {"start": QDate.currentDate().addDays(-21), "end": QDate.currentDate().addDays(-1)},
            "icon": "🌊"
        },

        # 多观测全球海洋海表盐度和密度数据集 (2024-2026)
        "海表盐度/密度（2024-2026）": {
            "id": "cmems_obs-mob_glo_phy-sss_nrt_multi_P1D",
            "core_variables": ["sos", "dos"],
            "other_variables": ["sos_error", "dos_error", "sea_ice_fraction"],
            "descriptions": {
                "sos": "海表盐度(PSU)",
                "dos": "海表密度(kg/m³)",
                "sos_error": "盐度误差(PSU)",
                "dos_error": "密度误差(kg/m³)",
                "sea_ice_fraction": "海冰分数(%)"
            },
            "time_range": {"start": QDate.currentDate().addDays(-21), "end": QDate.currentDate().addDays(-1)},
            "icon": "🌊"
        },

        # 生物地球化学预报数据集 (1993-2022)
        "生物地球化学预报（1993-2022）": {
            "id": "cmems_mod_glo_bgc_my_0.25deg_P1D-m",
            "core_variables": ["chl", "o2", "nppv"],
            "other_variables": ["no3", "po4", "si"],
            "descriptions": {
                "chl": "叶绿素(mg/m³)",
                "o2": "溶解氧(mmol/m³)",
                "nppv": "初级生产力(mg/m³/day)",
                "no3": "硝酸盐(mmol/m³)",
                "po4": "磷酸盐(mmol/m³)",
                "si": "硅酸盐(mmol/m³)"
            },
            "time_range": {"start": QDate.currentDate().addDays(-21), "end": QDate.currentDate().addDays(-1)},
            "icon": "🔮"
        },

        # 生物地球化学预报数据集 (2022-2026)
        "生物地球化学预报-1（2022-2026）": {
            "id": "cmems_mod_glo_bgc-pft_anfc_0.25deg_P1D-m",
            "core_variables": ["chl"],
            "other_variables": ["phyc"],
            "descriptions": {
                "chl": "叶绿素(mg/m³)",
                "phyc": "以海水中碳表示的浮游植物摩尔浓度(mmol/m³)",
            },
            "time_range": {"start": QDate.currentDate().addDays(-21), "end": QDate.currentDate().addDays(-1)},
            "icon": "🔮"
        },

        # 生物地球化学预报数据集 (2022-2026)
        "生物地球化学预报-2（2022-2026）": {
            "id": "cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m",
            "core_variables": ["o2", "nppv"],
            "other_variables": [],  # 没有其他变量
            "descriptions": {
                "o2": "溶解氧(mmol/m³)",
                "nppv": "初级生产力(mg/m³/day)"
            },
            "time_range": {"start": QDate.currentDate().addDays(-21), "end": QDate.currentDate().addDays(-1)},
            "icon": "🔮"
        }
    }

    DEFAULT_BBOX = [117.5, 121.5, 37, 41]  # 渤海区域范围 [min_lon, max_lon, min_lat, max_lat]
    DEFAULT_POINT = [119.5, 39.0]  # 默认选取点 [经度, 纬度]

    def __init__(self):
        super().__init__()
        self.dataset_manager = DatasetManager()
        self.current_variable = ""
        self.current_view = "spatial"  # "spatial" or "timeseries"

        # 添加以下初始化
        self.dataset_list = None
        self.variable_list = None
        self.metadata_view = None
        self.current_dataset = None  # 确保初始化

        # 添加输出目录属性
        self.output_dir = "processed_data"  # 默认输出目录

        # ========== 添加实时监测属性 ==========
        self.realtime_timer = QTimer(self)
        self.realtime_timer.timeout.connect(self.update_realtime_view)
        self.realtime_data = None
        self.realtime_active = False
        # ========== 结束添加 ==========

        # 初始化凭据变量
        self.username = None
        self.password = None
        self.remember_credentials = False

        self.init_ui()
        self.setWindowTitle("海洋数据监测预报系统")
        self.resize(1400, 900)
        self.setWindowIcon(QIcon(self.create_app_icon()))

    def create_app_icon(self):
        # 使用PNG图标文件（放在代码同级目录下）
        icon_path = os.path.join(os.path.dirname(__file__), "icon.png")
        if os.path.exists(icon_path):
            return QIcon(icon_path)
        # 如果找不到图标文件，回退到蓝色方块
        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.blue)
        return QIcon(pixmap)

    def init_ui(self):
        # 创建菜单栏
        self.init_menubar()

        # 主窗口
        main_widget = QWidget()
        main_layout = QVBoxLayout(main_widget)

        # 创建选项卡
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)

        # 创建标签页
        self.create_download_tab()
        self.create_monitor_tab()
        self.create_processing_tab()
        # 修改模型预测模块，传递输出目录
        self.model_prediction_tab = ModelPredictionWidget(self, output_dir=self.output_dir)
        self.tab_widget.addTab(self.model_prediction_tab, "模型预测")
        self.create_help_tab()

        # 创建数据集面板
        self.create_dataset_dock()

        # 创建大模型分析面板（右侧停靠）
        self.ai_dock = None
        if AI_AVAILABLE:
            self.ai_dock = AIAssistantDock(
                self,
                results_provider=self._ai_results,
                regions_provider=self._ai_regions,
                runner_provider=self._ai_runner,
                results_consumer=self._ai_consume_results,
            )
            self.addDockWidget(Qt.RightDockWidgetArea, self.ai_dock)

        # 状态栏
        self.status_bar = self.statusBar()
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(300)
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)
        self.status_label = QLabel("准备就绪")
        self.status_bar.addWidget(self.status_label)

        self.setCentralWidget(main_widget)

    # ------------------------------------------------------------------
    # 供大模型分析面板读取当前预报结果
    # ------------------------------------------------------------------
    def _ai_results(self):
        """返回当前显示模型组的预报结果 {变量名: ndarray(7,80,80)}。"""
        widget = getattr(self, "model_prediction_tab", None)
        if widget is None:
            return {}
        group = getattr(widget, "current_prediction_group", 1)
        if group == 1:
            return getattr(widget, "complete_prediction_group1", {}) or {}
        return getattr(widget, "complete_prediction_group2", {}) or {}

    def _ai_regions(self):
        """返回当前有效的区域 id 列表。"""
        widget = getattr(self, "model_prediction_tab", None)
        if widget is None:
            return []
        return list(getattr(widget, "valid_regions", []) or [])

    def _ai_runner(self):
        """构造（并缓存）模型运行器，供 AI 真正触发推理。"""
        if getattr(self, "_ai_runner_cache", None) is None:
            from model_runtime import ForecastRunner

            widget = getattr(self, "model_prediction_tab", None)
            model_dir = getattr(widget, "region_model_dir_dts", "./regions_models_DTS") if widget else "./regions_models_DTS"
            self._ai_runner_cache = ForecastRunner(model_dir=model_dir)
        return self._ai_runner_cache

    def _ai_consume_results(self, results):
        """AI 触发推理后，把结果写回预测控件并重绘。"""
        widget = getattr(self, "model_prediction_tab", None)
        if widget is None or not results:
            return
        group = getattr(widget, "current_prediction_group", 1)
        if group == 1:
            widget.complete_prediction_group1 = dict(results)
        else:
            widget.complete_prediction_group2 = dict(results)
        widget.update_all_plots()

    def init_menubar(self):
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件")

        new_action = QAction("新建", self)
        new_action.triggered.connect(self.new_project)
        file_menu.addAction(new_action)

        open_action = QAction("打开项目", self)
        open_action.triggered.connect(self.open_project)
        file_menu.addAction(open_action)

        save_action = QAction("保存项目", self)
        save_action.triggered.connect(self.save_project)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        exit_action = QAction("退出", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 视图菜单
        view_menu = menubar.addMenu("视图")
        self.view_dock = view_menu.addAction("数据集面板")
        self.view_dock.setCheckable(True)
        self.view_dock.setChecked(True)
        self.view_dock.triggered.connect(self.toggle_dataset_panel)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助")
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def toggle_dataset_panel(self, visible):
        """显示/隐藏数据集面板"""
        if not hasattr(self, 'dataset_dock'):
            self.create_dataset_dock()
        self.dataset_dock.setVisible(visible)

    def create_dataset_dock(self):
        """创建数据集面板"""
        self.dataset_dock = QDockWidget("数据集", self)
        self.dataset_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)

        dock_content = QWidget()
        layout = QVBoxLayout(dock_content)

        # 数据集列表
        self.dataset_list = QListWidget()
        self.dataset_list.setSelectionMode(QListWidget.SingleSelection)
        self.dataset_list.itemSelectionChanged.connect(self.dataset_selected_from_list)
        layout.addWidget(QLabel("已加载的数据集:"))
        layout.addWidget(self.dataset_list)

        # 添加删除按钮
        delete_btn_layout = QHBoxLayout()
        self.delete_dataset_btn = QPushButton("删除选中数据集")
        self.delete_dataset_btn.setIcon(QIcon.fromTheme("edit-delete"))
        self.delete_dataset_btn.setStyleSheet("background-color: #f44336; color: white;")
        self.delete_dataset_btn.clicked.connect(self.delete_selected_dataset)
        delete_btn_layout.addWidget(self.delete_dataset_btn)
        layout.addLayout(delete_btn_layout)

        # 变量列表
        self.variable_list = QListWidget()
        self.variable_list.setSelectionMode(QListWidget.SingleSelection)
        self.variable_list.itemSelectionChanged.connect(self.variable_selected_from_list)
        layout.addWidget(QLabel("数据集中的变量:"))
        layout.addWidget(self.variable_list)

        # 元数据视图
        self.metadata_view = QTextEdit()
        self.metadata_view.setReadOnly(True)
        layout.addWidget(QLabel("元数据:"))
        layout.addWidget(self.metadata_view)

        self.dataset_dock.setWidget(dock_content)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dataset_dock)

        # 初始化数据集列表
        self.update_dataset_list()

    def delete_selected_dataset(self):
        """删除选中的数据集"""
        selected_items = self.dataset_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先选择一个数据集")
            return

        # 确认删除
        dataset_name = selected_items[0].text()
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除数据集 '{dataset_name}' 吗?\n此操作不可撤销。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.No:
            return

        # 从数据集管理器中删除
        success = self.dataset_manager.remove_dataset(dataset_name)

        if success:
            # 更新UI
            self.update_dataset_list()
            self.update_dataset_combo()

            # 更新状态栏
            self.status_label.setText(f"数据集 '{dataset_name}' 已删除")

            # 如果删除了当前数据集，重置显示
            if self.current_dataset == dataset_name:
                self.current_dataset = None
                self.current_variable = ""
                self.map_canvas.figure.clear()
                self.map_canvas.draw()

                # 清空变量列表和元数据视图
                self.variable_list.clear()
                self.metadata_view.clear()

            # 检查是否还有数据集
            if self.dataset_list.count() > 0:
                # 自动选择第一个数据集
                self.dataset_list.item(0).setSelected(True)
                # 强制更新变量列表和元数据视图
                self.dataset_selected_from_list()
        else:
            QMessageBox.warning(self, "错误", f"删除数据集 '{dataset_name}' 失败")

    def update_dataset_list(self):
        """更新数据集列表"""
        self.dataset_list.clear()
        for dataset_name in self.dataset_manager.list_datasets():
            item = QListWidgetItem(dataset_name)
            self.dataset_list.addItem(item)

            # 设置图标
            ds = self.dataset_manager.get_dataset(dataset_name)
            if ds and 'source' in ds.attrs:
                source = ds.attrs['source']
                for ds_info in self.DATASETS.values():
                    if ds_info['id'] == source:
                        item.setIcon(QIcon(ds_info.get('icon', '📁')))

        # 如果没有数据集，禁用删除按钮
        self.delete_dataset_btn.setEnabled(self.dataset_list.count() > 0)

        # 默认选择第一个（如果有）
        if self.dataset_list.count() > 0:
            self.dataset_list.item(0).setSelected(True)
            # 确保更新当前数据集
            self.current_dataset = self.dataset_list.item(0).text()

    def dataset_selected_from_list(self):
        """从列表中选择数据集"""
        items = self.dataset_list.selectedItems()
        if not items:
            return

        dataset_name = items[0].text()
        self.current_dataset = dataset_name
        ds = self.dataset_manager.get_dataset(dataset_name)

        if ds is None:
            return

        # 更新变量列表
        self.variable_list.clear()
        variables = self.dataset_manager.get_variables(dataset_name)

        # 获取变量描述信息
        var_descriptions = {}
        if ds and 'source' in ds.attrs:
            source = ds.attrs['source']
            for ds_info in self.DATASETS.values():
                if ds_info['id'] == source:
                    var_descriptions = ds_info.get('descriptions', {})

        for var in variables:
            item = QListWidgetItem(var)
            item.setToolTip(var_descriptions.get(var, var))
            self.variable_list.addItem(item)

        # 更新元数据视图
        metadata = self.dataset_manager.get_metadata(dataset_name)
        self.metadata_view.clear()
        if metadata:
            text = f"数据集: {dataset_name}\n"
            text += f"来源: {metadata.get('source', '未知')}\n"
            text += f"加载时间: {metadata.get('load_time', '未知')}\n"
            text += f"文件大小: {metadata.get('size', 0) / 1024 / 1024:.2f} MB\n"
            text += f"维度: {metadata.get('dimensions', {})}\n"
            text += f"变量数: {len(metadata.get('variables', []))}\n"
            text += "变量列表: " + ", ".join(metadata.get('variables', []))
            self.metadata_view.setText(text)

        # 更新监测页面的数据集选择
        self.update_dataset_combo()

    def variable_selected_from_list(self):
        """从列表中选择变量"""
        try:
            items = self.variable_list.selectedItems()
            if not items:
                return

            var_name = items[0].text()
            self.current_variable = var_name

            # 更新地图显示
            ds_name = self.current_dataset
            if not ds_name:
                return

            ds = self.dataset_manager.get_dataset(ds_name)
            if not ds or var_name not in ds:
                return

            if self.current_view == "spatial":
                self.map_canvas.plot_spatial(ds, var_name)
            elif self.current_view == "timeseries":
                # 重置时间滑块
                if self.time_slider:
                    self.time_slider.setValue(0)
                self.update_timeseries()
        except Exception as e:
            print(f"变量选择错误: {str(e)}")
            QMessageBox.warning(self, "错误", f"处理变量选择时出错: {str(e)}")

    def create_download_tab(self):
        """创建数据下载标签页"""
        download_tab = QWidget()
        layout = QVBoxLayout(download_tab)

        # 标题
        title = QLabel("海洋数据下载")
        title_font = QFont("Microsoft YaHei UI", 16, QFont.Bold)
        title.setFont(title_font)
        layout.addWidget(title)

        # 数据源选择组
        source_group = QGroupBox("数据源设置")
        source_layout = QGridLayout(source_group)

        # 数据集选择
        source_layout.addWidget(QLabel("数据集:"), 0, 0)
        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(300)

        # 添加带图标的数据集选项
        for ds_name, ds_info in self.DATASETS.items():
            icon_text = ds_info.get('icon', '') + " " + ds_name
            self.dataset_combo.addItem(icon_text, ds_name)

        self.dataset_combo.currentIndexChanged.connect(self.update_download_options)
        source_layout.addWidget(self.dataset_combo, 0, 1)

        # 时间范围
        source_layout.addWidget(QLabel("时间范围:"), 1, 0)
        time_layout = QHBoxLayout()
        self.start_date_edit = QDateEdit(QDate.currentDate().addMonths(-1))
        self.start_date_edit.setCalendarPopup(True)
        self.end_date_edit = QDateEdit(QDate.currentDate())
        self.end_date_edit.setCalendarPopup(True)
        time_layout.addWidget(self.start_date_edit)
        time_layout.addWidget(QLabel("至"))
        time_layout.addWidget(self.end_date_edit)
        source_layout.addLayout(time_layout, 1, 1)

        # 区域设置
        source_layout.addWidget(QLabel("区域范围:"), 2, 0)
        region_layout = QGridLayout()
        region_layout.addWidget(QLabel("经度范围:"), 0, 0)
        self.min_lon_input = QDoubleSpinBox()
        self.min_lon_input.setRange(-180, 180)
        self.min_lon_input.setValue(self.DEFAULT_BBOX[0])
        self.min_lon_input.setDecimals(2)
        region_layout.addWidget(self.min_lon_input, 0, 1)
        region_layout.addWidget(QLabel("至"), 0, 2)
        self.max_lon_input = QDoubleSpinBox()
        self.max_lon_input.setRange(-180, 180)
        self.max_lon_input.setValue(self.DEFAULT_BBOX[1])
        self.max_lon_input.setDecimals(2)
        region_layout.addWidget(self.max_lon_input, 0, 3)

        region_layout.addWidget(QLabel("纬度范围:"), 1, 0)
        self.min_lat_input = QDoubleSpinBox()
        self.min_lat_input.setRange(-90, 90)
        self.min_lat_input.setValue(self.DEFAULT_BBOX[2])
        self.min_lat_input.setDecimals(2)
        region_layout.addWidget(self.min_lat_input, 1, 1)
        region_layout.addWidget(QLabel("至"), 1, 2)
        self.max_lat_input = QDoubleSpinBox()
        self.max_lat_input.setRange(-90, 90)
        self.max_lat_input.setValue(self.DEFAULT_BBOX[3])
        self.max_lat_input.setDecimals(2)
        region_layout.addWidget(self.max_lat_input, 1, 3)
        source_layout.addLayout(region_layout, 2, 1)

        layout.addWidget(source_group)

        # 变量选择组
        var_group = QGroupBox("选择变量")
        var_layout = QVBoxLayout(var_group)

        # 添加变量选择树
        self.var_tree = QTreeView()
        self.var_model = QStandardItemModel()
        self.var_tree.setModel(self.var_model)
        self.var_tree.setHeaderHidden(True)
        var_layout.addWidget(self.var_tree)

        # 按钮区
        btn_layout = QHBoxLayout()
        self.select_all_btn = QPushButton("全选")
        self.select_all_btn.clicked.connect(self.select_all_variables)
        btn_layout.addWidget(self.select_all_btn)

        self.clear_all_btn = QPushButton("清除")
        self.clear_all_btn.clicked.connect(self.clear_all_variables)
        btn_layout.addWidget(self.clear_all_btn)

        var_layout.addLayout(btn_layout)
        layout.addWidget(var_group)

        # 输出设置组
        output_group = QGroupBox("输出设置")
        output_layout = QGridLayout(output_group)

        output_layout.addWidget(QLabel("输出目录:"), 0, 0)
        self.output_dir_edit = QLineEdit(os.path.expanduser("~"))
        self.browse_btn = QPushButton("浏览...")
        self.browse_btn.clicked.connect(self.handle_browse_output_dir)  # 确保连接正确
        output_layout.addWidget(self.output_dir_edit, 0, 1)
        output_layout.addWidget(self.browse_btn, 0, 2)

        # 添加文件命名输入框
        output_layout.addWidget(QLabel("文件命名:"), 1, 0)
        self.filename_edit = QLineEdit("{dataset}_{variables}_{start_date}_{end_date}.nc")
        self.filename_edit.setToolTip(
            "可用变量: {dataset}, {start_date}, {end_date}, {variables}, {min_lon}, {max_lon}, {min_lat}, {max_lat}")
        output_layout.addWidget(self.filename_edit, 1, 1, 1, 2)

        layout.addWidget(output_group)

        # 下载按钮组
        download_btn_layout = QHBoxLayout()
        self.download_btn = QPushButton("开始下载")
        self.download_btn.setStyleSheet("background-color: #4CAF50; color: white;")
        self.download_btn.clicked.connect(self.start_download)
        self.download_btn.setMinimumHeight(40)

        self.cancel_download_btn = QPushButton("取消下载")
        self.cancel_download_btn.setStyleSheet("background-color: #f44336; color: white;")
        self.cancel_download_btn.clicked.connect(self.cancel_download)
        self.cancel_download_btn.setEnabled(False)
        self.cancel_download_btn.setMinimumHeight(40)

        download_btn_layout.addWidget(self.download_btn)
        download_btn_layout.addWidget(self.cancel_download_btn)
        layout.addLayout(download_btn_layout)

        # 日志视图
        self.log_view = QTextEdit()  # 创建日志视图
        self.log_view.setReadOnly(True)
        layout.addWidget(QLabel("日志:"))
        layout.addWidget(self.log_view)

        # 初始化变量选择树
        self.update_download_options()

        self.tab_widget.addTab(download_tab, "数据下载")

    def handle_browse_output_dir(self):
        """处理浏览按钮点击，选择输出目录"""
        # 确保窗口激活
        self.activateWindow()
        self.raise_()

        # 获取当前路径
        current_path = self.output_dir_edit.text()
        if not current_path or not os.path.isdir(current_path):
            current_path = os.path.expanduser("~")

        # 创建并显示对话框
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "选择输出目录",
            current_path,
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )

        if dir_path:
            self.output_dir_edit.setText(dir_path)
            self.log_view.append(f"输出目录已设置为: {dir_path}")

    def select_all_variables(self):
        """选择所有变量"""
        for i in range(self.var_model.rowCount()):
            item = self.var_model.item(i)
            item.setCheckState(Qt.Checked)

    def clear_all_variables(self):
        """清除所有变量选择"""
        for i in range(self.var_model.rowCount()):
            item = self.var_model.item(i)
            item.setCheckState(Qt.Unchecked)

    def update_download_options(self):
        """更新下载选项，根据选择的数据集"""
        ds_name = self.dataset_combo.currentData()
        if not ds_name:
            return

        ds_info = self.DATASETS.get(ds_name)
        if not ds_info:
            return

        # 设置默认时间范围
        if 'time_range' in ds_info:
            self.start_date_edit.setDate(ds_info['time_range']['start'])
            self.end_date_edit.setDate(ds_info['time_range']['end'])

        # 更新变量选择树
        self.var_model.clear()
        self.var_model.setHorizontalHeaderLabels(['变量'])

        root_item = self.var_model.invisibleRootItem()

        # 核心变量组
        core_vars = QStandardItem("核心变量")
        core_vars.setSelectable(False)
        root_item.appendRow(core_vars)

        # 添加核心变量
        for var in ds_info['core_variables']:
            desc = ds_info['descriptions'].get(var, var)
            item = QStandardItem(f"{var}: {desc}")
            item.setCheckable(True)
            item.setCheckState(Qt.Checked)
            core_vars.appendRow(item)

        # 其他变量组（如果有其他变量）
        other_variables = ds_info.get('other_variables', [])
        if other_variables:
            other_vars = QStandardItem("其他变量")
            other_vars.setSelectable(False)
            root_item.appendRow(other_vars)

            # 添加其他变量
            for var in other_variables:
                desc = ds_info['descriptions'].get(var, var)
                item = QStandardItem(f"{var}: {desc}")
                item.setCheckable(True)
                item.setCheckState(Qt.Unchecked)
                other_vars.appendRow(item)

        # 展开所有节点
        self.var_tree.expandAll()

    def get_selected_variables(self):
        """获取选择的变量列表"""
        selected = []
        root = self.var_model.invisibleRootItem()
        for i in range(root.rowCount()):
            group = root.child(i)
            for j in range(group.rowCount()):
                item = group.child(j)
                if item.checkState() == Qt.Checked:
                    # 获取变量名（去除描述）
                    var_name = item.text().split(":")[0]
                    selected.append(var_name)
        return selected

    def start_download(self):
        """开始下载数据"""
        # 防止重复启动
        if hasattr(self, 'download_worker') and self.download_worker.isRunning():
            self.log_view.append("警告: 已有下载任务正在进行中")
            return

        if not CMAvailable:
            QMessageBox.critical(self, "模块缺失",
                                 "未安装Copernicus Marine库，无法执行下载操作\n"
                                 "请运行: pip install copernicusmarine")
            return

        ds_key = self.dataset_combo.currentData()
        ds_info = self.DATASETS.get(ds_key)

        if not ds_info:
            self.log_view.append("错误: 未选择数据集")
            return

        # 获取选择的变量 (需要修改为获取所有选择的变量)
        selected_vars = []
        root = self.var_model.invisibleRootItem()
        for i in range(root.rowCount()):
            group = root.child(i)
            for j in range(group.rowCount()):
                item = group.child(j)
                if item.checkState() == Qt.Checked:
                    # 获取变量名（去除描述）
                    var_name = item.text().split(":")[0].strip()
                    selected_vars.append(var_name)

        if not selected_vars:
            self.log_view.append("错误: 请至少选择一个变量")
            return

        # 获取时间范围
        start_date = self.start_date_edit.date()
        end_date = self.end_date_edit.date()

        # 验证时间范围
        if start_date > end_date:
            self.log_view.append("错误: 开始日期不能晚于结束日期")
            return

        # 获取区域参数
        bbox = [
            self.min_lon_input.value(),
            self.max_lon_input.value(),
            self.min_lat_input.value(),
            self.max_lat_input.value()
        ]

        # 验证区域范围
        if bbox[0] >= bbox[1] or bbox[2] >= bbox[3]:
            self.log_view.append("错误: 无效的区域范围")
            return

        # 获取输出目录
        output_dir = self.output_dir_edit.text()
        if not output_dir:
             output_dir = os.path.expanduser("~")

        # 获取文件名格式
        filename_format = self.filename_edit.text().strip()
        if not filename_format:
            filename_format = None

        # 创建下载线程
        self.download_worker = DownloadWorker(
            ds_info["id"],
            selected_vars,
            [start_date, end_date],
            bbox,
            output_dir,
            filename_format
        )

        # 连接信号
        self.download_worker.progress.connect(self.update_download_progress)
        self.download_worker.finished.connect(self.download_completed)
        self.download_worker.error.connect(self.download_failed)

        # 检查是否有保存的凭据
        if self.username and self.password:
            self.log_view.append("使用保存的登录凭据")
            self.download_worker.set_credentials(self.username, self.password, self.remember_credentials)
            self.initiate_download(ds_key, selected_vars, start_date, end_date, bbox, output_dir, filename_format)
        else:
            # 连接凭据请求信号
            self.download_worker.credentials_required.connect(self.request_credentials)

            # 启动下载
            self.log_view.append(f"开始下载 {ds_key} 数据集...")
            self.log_view.append(f"变量: {', '.join(selected_vars)}")
            self.log_view.append(f"时间范围: {start_date.toString('yyyy-MM-dd')} 至 {end_date.toString('yyyy-MM-dd')}")
            self.log_view.append(f"区域范围: 经度 [{bbox[0]}, {bbox[1]}], 纬度 [{bbox[2]}, {bbox[3]}]")
            self.log_view.append(f"输出目录: {output_dir}")
            if filename_format:
                self.log_view.append(f"文件名格式: {filename_format}")
            else:
                self.log_view.append("使用默认文件名格式")

            self.initiate_download(ds_key, selected_vars, start_date, end_date, bbox, output_dir, filename_format)

    def initiate_download(self, ds_key, selected_vars, start_date, end_date, bbox, output_dir, filename_format):
        """启动下载过程"""
        # 启动下载
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.download_btn.setEnabled(False)
        self.cancel_download_btn.setEnabled(True)
        self.status_label.setText("下载中...")

        self.download_worker.start()

    def request_credentials(self):
        """请求用户输入凭据"""
        dialog = CredentialsDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            username, password = dialog.get_credentials()
            remember = dialog.remember_credentials()
            if username and password:
                # 保存凭据到主应用程序
                self.username = username
                self.password = password
                self.remember_credentials = remember

                self.log_view.append("凭据已保存")
                if hasattr(self, 'download_worker'):
                    self.log_view.append("凭据已提供，继续下载...")
                    self.download_worker.set_credentials(username, password, remember)
            else:
                self.log_view.append("未提供有效的凭据，取消下载")
                if hasattr(self, 'download_worker'):
                    self.download_worker.cancel()
        else:
            self.log_view.append("用户取消凭据输入，下载取消")
            if hasattr(self, 'download_worker'):
                self.download_worker.cancel()

    def update_download_progress(self, progress, message):
        """更新下载进度"""
        self.progress_bar.setValue(progress)
        self.status_label.setText(message)
        self.log_view.append(f"[进度 {progress}%] {message}")

    def download_failed(self, error_msg):
        """下载失败处理 - 支持凭据错误重试"""
        self.progress_bar.setVisible(False)
        self.download_btn.setEnabled(True)
        self.cancel_download_btn.setEnabled(False)
        self.status_label.setText("下载失败")
        self.log_view.append(f"下载失败: {error_msg}")

        # 提供用户友好的错误提示
        if any(keyword in error_msg.lower() for keyword in ["credentials", "authentication", "login"]):
            msg = ("认证失败: 提供的凭据无效或已过期\n\n"
                   "可能原因:\n"
                   "1. 用户名或密码错误\n"
                   "2. 账户未激活\n"
                   "3. 免费账户配额已用完\n\n"
                   "是否要重新输入凭据重试？")
            reply = QMessageBox.question(self, "认证失败", msg,
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if reply == QMessageBox.Yes:
                # 清除旧凭据
                self.username = None
                self.password = None
                # 重新弹出凭据对话框
                self.request_credentials()
                # 如果用户输入了新凭据，重新启动下载
                if self.username and self.password:
                    self.log_view.append("已更新凭据，重新开始下载...")
                    self.start_download()
        elif "dataset" in error_msg.lower() and "available" in error_msg.lower():
            QMessageBox.critical(self, "数据集不可用",
                                 "请求的数据集或时间范围不可用\n"
                                 "请检查数据产品目录: https://catalogue.marine.copernicus.eu")
        else:
            QMessageBox.critical(self, "下载错误", error_msg)

    def download_completed(self, file_paths):
        """下载完成处理"""
        self.progress_bar.setVisible(False)
        self.download_btn.setEnabled(True)
        self.cancel_download_btn.setEnabled(False)
        self.status_label.setText("下载完成")

        for file_path in file_paths:
            self.log_view.append(f"下载完成: {file_path}")

            # 确保文件名不会重复且不会截断
            base_name = os.path.basename(file_path)
            if len(base_name) > 30:
                base_name = base_name[:27] + "..."
            else:
                base_name = base_name.rsplit('.', 1)[0]  # 去掉扩展名

            # 检查是否已经存在同名数据集
            existing_datasets = self.dataset_manager.list_datasets()
            counter = 1
            new_name = base_name
            while new_name in existing_datasets:
                new_name = f"{base_name}_{counter}"
                counter += 1

            # 使用新名称
            success, result = self.dataset_manager.add_dataset(file_path, new_name)

            if success:
                self.log_view.append(f"数据集已加载: {result}")
            else:
                self.log_view.append(f"加载数据集失败: {result}")

        # 更新数据集面板
        self.update_dataset_list()

        # 添加以下代码来刷新选中的数据集和变量显示
        if self.dataset_list.count() > 0:
            # 选择最新添加的数据集（即最后一个）
            self.dataset_list.item(self.dataset_list.count() - 1).setSelected(True)
            # 强制更新变量列表和元数据视图
            self.dataset_selected_from_list()

    def cancel_download(self):
        """取消下载"""
        if hasattr(self, 'download_worker'):
            self.download_worker.cancel()
        # 恢复按钮状态，允许重新下载
        self.progress_bar.setVisible(False)
        self.download_btn.setEnabled(True)
        self.cancel_download_btn.setEnabled(False)
        self.status_label.setText("下载已取消")

    def create_monitor_tab(self):
        """创建监测分析标签页"""
        monitor_tab = QWidget()
        main_layout = QVBoxLayout(monitor_tab)

        # 标题
        title = QLabel("海洋数据监测与分析")
        title_font = QFont("Microsoft YaHei UI", 16, QFont.Bold)
        title.setFont(title_font)
        main_layout.addWidget(title)

        # 上下分屏布局
        splitter = QSplitter(Qt.Vertical)

        # 上部控制面板
        control_panel = QWidget()
        control_layout = QGridLayout(control_panel)

        # 数据集选择
        control_layout.addWidget(QLabel("数据集:"), 0, 0)
        self.dataset_combo_monitor = QComboBox()
        self.dataset_combo_monitor.currentIndexChanged.connect(self.dataset_selected)
        control_layout.addWidget(self.dataset_combo_monitor, 0, 1)

        self.load_data_btn = QPushButton("加载数据")
        self.load_data_btn.clicked.connect(self.load_dataset_from_file)
        control_layout.addWidget(self.load_data_btn, 0, 2)

        # 变量选择
        control_layout.addWidget(QLabel("变量:"), 1, 0)
        self.var_combo = QComboBox()
        self.var_combo.setEditable(True)
        self.var_combo.setInsertPolicy(QComboBox.NoInsert)
        self.var_combo.completer().setCompletionMode(QCompleter.PopupCompletion)

        # 添加信号连接
        self.var_combo.currentIndexChanged.connect(self.var_selected)
        self.var_combo.editTextChanged.connect(self.var_text_changed)

        control_layout.addWidget(self.var_combo, 1, 1)

        # 时间控制
        control_layout.addWidget(QLabel("时间步:"), 2, 0)
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setRange(0, 100)
        self.time_slider.setTickPosition(QSlider.TicksBelow)
        self.time_slider.setTickInterval(10)
        self.time_slider.valueChanged.connect(self.time_changed)
        control_layout.addWidget(self.time_slider, 2, 1)

        self.time_label = QLabel("0/0")
        control_layout.addWidget(self.time_label, 2, 2)

        # 位置控制
        control_layout.addWidget(QLabel("位置:"), 3, 0)
        loc_layout = QHBoxLayout()
        self.lon_input = QDoubleSpinBox()
        self.lon_input.setRange(-180, 180)
        self.lon_input.setValue(self.DEFAULT_POINT[0])
        self.lon_input.setDecimals(3)
        self.lon_input.setPrefix("经度: ")
        self.lon_input.setSuffix("°E")
        self.lon_input.valueChanged.connect(self.location_changed)

        self.lat_input = QDoubleSpinBox()
        self.lat_input.setRange(-90, 90)
        self.lat_input.setValue(self.DEFAULT_POINT[1])
        self.lat_input.setDecimals(3)
        self.lat_input.setPrefix("纬度: ")
        self.lat_input.setSuffix("°N")
        self.lat_input.valueChanged.connect(self.location_changed)

        loc_layout.addWidget(self.lon_input)
        loc_layout.addWidget(self.lat_input)
        control_layout.addLayout(loc_layout, 3, 1, 1, 2)

        # 视图切换按钮
        view_btn_layout = QHBoxLayout()
        self.spatial_view_btn = QPushButton("空间视图")
        self.spatial_view_btn.setCheckable(True)
        self.spatial_view_btn.setChecked(True)
        self.spatial_view_btn.clicked.connect(self.switch_to_spatial_view)

        self.timeseries_view_btn = QPushButton("时间序列")
        self.timeseries_view_btn.setCheckable(True)
        self.timeseries_view_btn.clicked.connect(self.switch_to_timeseries_view)

        view_btn_layout.addWidget(self.spatial_view_btn)
        view_btn_layout.addWidget(self.timeseries_view_btn)
        control_layout.addLayout(view_btn_layout, 4, 1)

        # ========== 添加实时监测和刷新按钮 ==========
        # 实时监测控制组
        realtime_group = QGroupBox("实时监测")
        realtime_layout = QGridLayout(realtime_group)

        # 实时监测开关
        self.realtime_checkbox = QCheckBox("启用实时监测")
        self.realtime_checkbox.setStyleSheet("color: white;")
        realtime_layout.addWidget(self.realtime_checkbox, 0, 0, 1, 2)

        # 开始/停止按钮 - 初始状态禁用
        self.start_realtime_btn = QPushButton("开始实时监测")
        self.stop_realtime_btn = QPushButton("停止实时监测")
        self.start_realtime_btn.setEnabled(False)  # 初始禁用
        self.stop_realtime_btn.setEnabled(False)  # 初始禁用
        realtime_layout.addWidget(self.start_realtime_btn, 1, 0)
        realtime_layout.addWidget(self.stop_realtime_btn, 1, 1)

        # 状态标签
        self.realtime_status = QLabel("状态: 未启动")
        realtime_layout.addWidget(self.realtime_status, 2, 0, 1, 2)

        # 刷新按钮
        self.refresh_btn = QPushButton("刷新视图")
        self.refresh_btn.clicked.connect(self.refresh_visualization)
        realtime_layout.addWidget(self.refresh_btn, 3, 0, 1, 2)

        # 将实时监测组添加到控制布局
        control_layout.addWidget(realtime_group, 5, 0, 1, 3)  # 添加到第5行，跨3列

        # 连接信号
        self.start_realtime_btn.clicked.connect(self.start_realtime_monitoring)
        self.stop_realtime_btn.clicked.connect(self.stop_realtime_monitoring)
        self.realtime_checkbox.stateChanged.connect(self.toggle_realtime_controls)
        # ========== 结束添加 ==========

        splitter.addWidget(control_panel)

        # 下部的绘图区域
        self.map_canvas = MarineMapCanvas()
        splitter.addWidget(self.map_canvas)
        splitter.setSizes([200, 600])

        main_layout.addWidget(splitter)
        self.tab_widget.addTab(monitor_tab, "监测分析")

        # 初始选择第一个数据集
        self.update_dataset_combo()
        if self.dataset_combo_monitor.count() > 0:
            self.dataset_combo_monitor.setCurrentIndex(0)
            self.dataset_selected(0)

    def refresh_visualization(self):
        """刷新当前视图"""
        if self.realtime_checkbox.isChecked() or self.realtime_active:
            # 实时监测模式下，强制更新实时数据
            if not self.current_dataset or not self.current_variable:
                return

            ds = self.dataset_manager.get_dataset(self.current_dataset)
            if not ds:
                return

            # ========== 改动点：刷新前先更新位置 ==========
            # 记录当前位置
            point_coords = (self.lon_input.value(), self.lat_input.value())
            self.map_canvas.set_current_point(point_coords[0], point_coords[1])

            # 如果正在运行实时监测，更新实时数据
            if self.realtime_active:
                self.update_realtime_data(ds)

            self.update_map_display()
        else:
            # ========== 改动点：历史监测模式下，刷新位置和时间序列 ==========
            # 记录当前位置
            point_coords = (self.lon_input.value(), self.lat_input.value())
            self.map_canvas.set_current_point(point_coords[0], point_coords[1])

            # 更新视图
            if self.current_view == "spatial":
                self.update_map_display()
            elif self.current_view == "timeseries":
                self.update_timeseries()

    def toggle_realtime_controls(self, state):
        """切换实时监测控件状态"""
        enabled = state == Qt.Checked
        # ========== 改动点：启用/禁用开始按钮 ==========
        self.start_realtime_btn.setEnabled(enabled)
        self.stop_realtime_btn.setEnabled(False)

        if enabled:
            self.realtime_status.setText("状态: 准备就绪")
            # 激活实时监测但尚未开始时的处理
            if not self.realtime_active:
                # 刷新视图以显示当前状态
                self.refresh_visualization()
        else:
            self.realtime_status.setText("状态: 禁用")
            # 停止实时监测（如果正在运行）
            if self.realtime_active:
                self.stop_realtime_monitoring()
            # 刷新视图以回到历史数据
            self.refresh_visualization()

    def start_realtime_monitoring(self):
        """启动实时监测"""
        if not self.current_dataset or not self.current_variable:
            QMessageBox.warning(self, "警告", "请先选择数据集和变量")
            return

        # 获取当前数据集
        ds = self.dataset_manager.get_dataset(self.current_dataset)
        if not ds:
            return

        # 设置定时器每2小时更新一次 (2小时 = 7200000毫秒)
        self.realtime_timer.timeout.connect(self.update_realtime_view)
        self.realtime_timer.start(7200000)

        # 更新按钮状态
        self.start_realtime_btn.setEnabled(False)
        self.stop_realtime_btn.setEnabled(True)
        self.realtime_status.setText("状态: 运行中 (每2小时更新)")

        # 立即更新一次数据
        self.update_realtime_data(ds)

        # ========== 改动点：强制切换到空间视图 ==========
        if self.current_view != "spatial":
            self.switch_to_spatial_view()

        # 设置实时监测激活标志
        self.realtime_active = True

    def stop_realtime_monitoring(self):
        """停止实时监测"""
        self.realtime_timer.stop()
        self.start_realtime_btn.setEnabled(True)
        self.stop_realtime_btn.setEnabled(False)
        self.realtime_status.setText("状态: 已停止")
        self.realtime_active = False

        # ========== 改动点：恢复历史监测可视化 ==========
        # 刷新视图以回到历史数据
        self.refresh_visualization()

    def update_realtime_view(self):
        """更新实时监测视图"""
        if not self.realtime_active or not self.current_dataset or not self.current_variable:
            return

        # 获取数据集
        ds = self.dataset_manager.get_dataset(self.current_dataset)
        if not ds:
            return

        # 更新实时数据
        self.update_realtime_data(ds)  # 传递数据集参数

        # 更新视图
        if self.current_view == "spatial":
            self.update_realtime_spatial_view(ds)
        elif self.current_view == "timeseries":
            self.update_realtime_timeseries_view(ds)

    def update_realtime_data(self, dataset):
        """更新实时监测数据（反演当前数据）"""
        # 获取变量数据
        da = dataset[self.current_variable]

        # 检查是否有时间维度
        if 'time' not in da.dims:
            QMessageBox.warning(self, "警告", "该变量没有时间维度，无法进行实时监测")
            return

        # 获取最新时间的数据
        last_time = da.time.values[-1]

        # ========== 添加维度处理 ==========
        # 处理高维数据：选择深度=0（表层）并移除单维度
        if 'depth' in da.dims:
            # 尝试选择深度=0
            try:
                last_data = da.sel(time=last_time, depth=0).squeeze().values
            except:
                # 如果失败，选择最接近0的值
                depth_values = da.depth.values
                closest_depth = depth_values[np.abs(depth_values - 0).argmin()]
                last_data = da.sel(time=last_time, depth=closest_depth).squeeze().values
        else:
            last_data = da.sel(time=last_time).squeeze().values
        # ========== 结束修改 ==========

        # 使用多项式拟合反演未来数据
        # 使用最近7天的数据拟合（如果可用）
        time_values = da.time.values
        if len(time_values) >= 7:
            # 获取最近7天的数据
            # ========== 添加维度处理 ==========
            if 'depth' in da.dims:
                try:
                    recent_da = da.sel(depth=0, method='nearest').isel(time=slice(-7, None))
                except:
                    depth_values = da.depth.values
                    closest_depth = depth_values[np.abs(depth_values - 0).argmin()]
                    recent_da = da.sel(depth=closest_depth, method='nearest').isel(time=slice(-7, None))
            else:
                recent_da = da.isel(time=slice(-7, None))
            # ========== 结束修改 ==========

            # 对每个空间点进行拟合
            future_data = np.zeros_like(last_data)

            # ========== 添加维度检查 ==========
            # 确保数据是三维的 (时间, 纬度, 经度)
            if len(recent_da.shape) == 3:
                for i in range(recent_da.shape[1]):
                    for j in range(recent_da.shape[2]):
                        # 获取时间序列
                        series = recent_da.values[:, i, j]

                        # 检查序列是否有效
                        if np.all(np.isnan(series)) or np.all(series == 0):
                            future_data[i, j] = np.nan  # 设为NaN表示陆地
                            continue

                        # 使用二次多项式拟合
                        time_index = np.arange(len(series))
                        try:
                            coeffs = np.polyfit(time_index, series, 2)
                            poly = np.poly1d(coeffs)

                            # 预测下一个时间点的值
                            future_data[i, j] = poly(len(series))
                        except:
                            # 拟合失败时使用最近值
                            future_data[i, j] = series[-1]
            else:
                # 维度不匹配，使用最近的数据
                future_data = last_data
            # ========== 结束添加 ==========

            # 保存实时数据
            self.realtime_data = future_data
        else:
            # 数据不足时使用最近的数据
            self.realtime_data = last_data

        # 记录更新时间
        self.realtime_time = datetime.datetime.now()

        # 更新可视化（只在空间视图下更新）
        if self.current_view == "spatial":
            self.update_map_display()

    def update_realtime_spatial_view(self, dataset):
        """更新实时监测空间视图"""
        # 获取当前时间
        current_time = datetime.datetime.now()

        # 调用绘图方法
        self.map_canvas.plot_spatial(
            dataset=dataset,
            variable=self.current_variable,
            realtime_data=self.realtime_data,
            realtime_time=current_time
        )

    def update_realtime_timeseries_view(self, dataset):
        """更新实时监测时间序列视图"""
        # 获取当前位置
        point_coords = (self.lon_input.value(), self.lat_input.value())

        # 计算当前位置的实时值
        # 创建经纬度网格
        lat_min, lat_max = 37, 41
        lon_min, lon_max = 117.5, 121.5
        lat_coords = np.linspace(lat_min, lat_max, self.realtime_data.shape[0])
        lon_coords = np.linspace(lon_min, lon_max, self.realtime_data.shape[1])

        # 找到最接近的网格点
        lat_idx = np.abs(lat_coords - point_coords[1]).argmin()
        lon_idx = np.abs(lon_coords - point_coords[0]).argmin()

        # 获取实时值
        realtime_value = self.realtime_data[lat_idx, lon_idx]

        # 更新时间序列视图
        self.map_canvas.plot_timeseries(
            dataset=dataset,
            variable=self.current_variable,
            point_coords=point_coords,
            realtime_value=realtime_value,
            realtime_time=datetime.datetime.now()
        )

    def update_dataset_combo(self):
        """更新监测标签页中的数据集下拉框"""
        self.dataset_combo_monitor.clear()
        for dataset_name in self.dataset_manager.list_datasets():
            # 尝试获取数据集的图标
            ds = self.dataset_manager.get_dataset(dataset_name)
            icon = QIcon()
            if ds and 'source' in ds.attrs:
                source = ds.attrs['source']
                for ds_info in self.DATASETS.values():
                    if ds_info['id'] == source:
                        icon = QIcon(ds_info.get('icon', ''))

            self.dataset_combo_monitor.addItem(icon, dataset_name, dataset_name)

        # 默认选择当前选中的数据集
        if self.current_dataset:
            index = self.dataset_combo_monitor.findData(self.current_dataset)
            if index >= 0:
                self.dataset_combo_monitor.setCurrentIndex(index)

    def dataset_selected(self, index):
        """选择数据集"""
        if index < 0:
            return

        dataset_name = self.dataset_combo_monitor.itemData(index)
        if not dataset_name:
            return

        ds = self.dataset_manager.get_dataset(dataset_name)
        if not ds:
            return

        self.current_dataset = dataset_name

        # 更新变量选择框
        self.var_combo.clear()
        variables = self.dataset_manager.get_variables(dataset_name)

        # 获取变量描述信息
        var_descriptions = {}
        if ds and 'source' in ds.attrs:
            source = ds.attrs['source']
            for ds_info in self.DATASETS.values():
                if ds_info['id'] == source:
                    var_descriptions = ds_info.get('descriptions', {})

        # 添加变量到组合框 - 存储原始变量名作为数据
        for var in variables:
            desc = var_descriptions.get(var, var)
            self.var_combo.addItem(f"{var}: {desc}", var)

        # 默认选择第一个变量并自动更新视图
        if self.var_combo.count() > 0:
            self.var_combo.setCurrentIndex(0)
            # 直接触发变量选择更新
            self.var_selected(0)

        # 更新时间控制
        self.update_time_controls(ds)

    def update_time_controls(self, dataset):
        """更新时间控制元素"""
        if 'time' in dataset.dims:
            time_len = len(dataset['time'])
            if time_len > 0:
                self.time_slider.setMaximum(time_len - 1)
                self.time_slider.setValue(0)
                self.time_label.setText(f"0/{time_len - 1}")
                self.time_slider.setEnabled(True)
            else:
                self.time_slider.setMaximum(0)
                self.time_label.setText("无时间维度数据")
                self.time_slider.setEnabled(False)
        else:
            self.time_slider.setMaximum(0)
            self.time_label.setText("无时间维度")
            self.time_slider.setEnabled(False)

    def var_selected(self, index):
        """组合框选择变量时调用"""
        if index < 0:
            return

        # 从组合框获取存储的变量名
        var_name = self.var_combo.itemData(index)
        if var_name:
            self.current_variable = var_name
            print(f"选择了变量: {var_name}")
            self.update_map_display()

    def var_text_changed(self, text):
        """当用户直接编辑变量名时调用"""
        # 处理可能的格式: "变量名: 描述"
        if ":" in text:
            var_name = text.split(":")[0].strip()
        else:
            var_name = text.strip()

        # 验证变量是否在数据集中
        if not self.current_dataset or not var_name:
            return

        ds = self.dataset_manager.get_dataset(self.current_dataset)
        if ds and var_name in ds.data_vars:
            self.current_variable = var_name
            print(f"直接输入变量: {var_name}")
            self.update_map_display()
        else:
            self.status_label.setText(f"无效变量: {var_name}")

    def time_changed(self, value):
        """时间滑块变化"""
        self.time_label.setText(f"{value}/{self.time_slider.maximum()}")

        # 仅在空间视图下更新时间步
        if self.current_view == "spatial":
            self.update_map_display()

    def location_changed(self):
        """位置变化时处理"""
        # ========== 改动点：位置变化不再自动刷新，需手动刷新 ==========
        # 只更新当前位置，不刷新视图
        point_coords = (self.lon_input.value(), self.lat_input.value())
        self.map_canvas.set_current_point(point_coords[0], point_coords[1])

    def update_map_display(self):
        """更新地图显示"""
        if not self.current_dataset or not self.current_variable:
            return

        ds = self.dataset_manager.get_dataset(self.current_dataset)
        if not ds:
            return

        # 添加安全保护，防止索引超出范围
        try:
            if self.current_view == "spatial":
                # 确保时间索引在有效范围内
                time_index = min(self.time_slider.value(), len(ds['time']) - 1) if 'time' in ds.dims else 0

                # ========== 添加实时监测支持 ==========
                if self.realtime_active and hasattr(self, 'realtime_data') and self.realtime_data is not None:
                    # 获取当前时间（模拟当天时间）
                    current_time = datetime.datetime.now()

                    # 调用plot_spatial显示实时数据
                    self.map_canvas.plot_spatial(
                        dataset=ds,
                        variable=self.current_variable,
                        realtime_data=self.realtime_data,
                        realtime_time=current_time
                    )
                else:
                    # 使用历史数据
                    self.map_canvas.plot_spatial(ds, self.current_variable, time_index)
                # ========== 结束修改 ==========
            elif self.current_view == "timeseries":
                self.update_timeseries()
        except Exception as e:
            print(f"地图显示错误: {str(e)}")
            QMessageBox.warning(self, "错误", f"地图显示错误: {str(e)}")

    def update_timeseries(self):
        """更新时间序列显示"""
        if not self.current_dataset or not self.current_variable:
            return

        ds = self.dataset_manager.get_dataset(self.current_dataset)
        if not ds:
            return

        try:
            point_coords = (self.lon_input.value(), self.lat_input.value())
            self.map_canvas.set_current_point(point_coords[0], point_coords[1])
            self.map_canvas.plot_timeseries(ds, self.current_variable, point_coords)
        except Exception as e:
            print(f"时间序列错误: {str(e)}")
            QMessageBox.warning(self, "错误", f"时间序列显示错误: {str(e)}")

    def switch_to_spatial_view(self):
        """切换到空间视图"""
        self.timeseries_view_btn.setChecked(False)
        self.spatial_view_btn.setChecked(True)
        self.current_view = "spatial"
        # ========== 改动点：切换视图时刷新显示 ==========
        self.refresh_visualization()

    def switch_to_timeseries_view(self):
        """切换到时间序列视图"""
        self.spatial_view_btn.setChecked(False)
        self.timeseries_view_btn.setChecked(True)
        self.current_view = "timeseries"
        # ========== 改动点：切换视图时刷新显示 ==========
        self.refresh_visualization()

    def load_dataset_from_file(self):
        """从文件加载数据集"""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "选择NetCDF文件", "", "NetCDF文件 (*.nc *.nc4);;所有文件 (*)"
        )

        if not file_paths:
            return

        last_added = None
        for file_path in file_paths:
            # 确保文件名不会重复且不会截断
            base_name = os.path.basename(file_path)
            if len(base_name) > 30:
                base_name = base_name[:27] + "..."
            else:
                base_name = base_name.rsplit('.', 1)[0]  # 去掉扩展名

            # 检查是否已经存在同名数据集
            existing_datasets = self.dataset_manager.list_datasets()
            counter = 1
            new_name = base_name
            while new_name in existing_datasets:
                new_name = f"{base_name}_{counter}"
                counter += 1

            # 使用新名称
            success, result = self.dataset_manager.add_dataset(file_path, new_name)

            if success:
                last_added = result
                self.log_view.append(f"数据集已加载: {result}")
            else:
                self.log_view.append(f"加载数据集失败: {result}")

        # 如果有成功加载的数据集，更新UI
        if last_added:
            self.current_dataset = last_added

            # 更新左侧数据集面板
            self.update_dataset_list()

            # 更新监测标签页的下拉框
            self.update_dataset_combo()

            # 选择最后加载的数据集
            if self.dataset_list:
                items = self.dataset_list.findItems(last_added, Qt.MatchExactly)
                if items:
                    self.dataset_list.setCurrentItem(items[0])

            # 更新地图显示
            if self.map_canvas:
                self.update_map_display()

    def update_data_management_list(self):
        """更新数据管理列表"""
        self.data_list.clear()
        for dataset_name in self.dataset_manager.list_datasets():
            item = QListWidgetItem(dataset_name)
            self.data_list.addItem(item)

            # 设置元数据工具提示
            metadata = self.dataset_manager.get_metadata(dataset_name)
            if metadata:
                tooltip = f"原始文件名: {metadata.get('original_name', '未知')}\n"
                tooltip += f"变量数: {len(metadata.get('variables', []))}\n"
                tooltip += f"大小: {metadata.get('size', 0) / 1024 / 1024:.2f} MB"
                item.setToolTip(tooltip)

            # 设置图标
            ds = self.dataset_manager.get_dataset(dataset_name)
            if ds and 'source' in ds.attrs:
                source = ds.attrs['source']
                for ds_info in self.DATASETS.values():
                    if ds_info['id'] == source:
                        item.setIcon(QIcon(ds_info.get('icon', '📁')))

        # 连接选择变化信号
        self.data_list.itemSelectionChanged.connect(self.show_selected_metadata)

    def show_selected_metadata(self):
        """显示选中数据集的元数据"""
        items = self.data_list.selectedItems()
        if not items:
            self.data_metadata_view.clear()
            return

        dataset_name = items[0].text()
        metadata = self.dataset_manager.get_metadata(dataset_name)

        if not metadata:
            self.data_metadata_view.clear()
            return

        text = f"数据集: {dataset_name}\n"
        text += f"原始文件名: {metadata.get('original_name', '未知')}\n"
        text += f"来源: {metadata.get('source', '未知')}\n"
        text += f"加载时间: {metadata.get('load_time', '未知')}\n"
        text += f"文件路径: {metadata.get('file_path', '未知')}\n"
        text += f"文件大小: {metadata.get('size', 0) / 1024 / 1024:.2f} MB\n"
        text += f"维度: {metadata.get('dimensions', {})}\n"
        text += f"变量数: {len(metadata.get('variables', []))}\n"
        text += "变量列表: " + ", ".join(metadata.get('variables', []))

        self.data_metadata_view.setText(text)

    def remove_selected_datasets(self):
        """移除选中的数据集"""
        selected_items = self.data_list.selectedItems()
        if not selected_items:
            return

        for item in selected_items:
            dataset_name = item.text()
            self.dataset_manager.remove_dataset(dataset_name)
            self.log_view.append(f"数据集已移除: {dataset_name}")

        # 更新列表
        self.update_data_management_list()
        self.update_dataset_combo()
        self.update_dataset_list()

    def export_selected_datasets(self):
        """导出选中的数据集"""
        selected_items = self.data_list.selectedItems()
        if not selected_items:
            return

        # 选择导出目录
        export_dir = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if not export_dir:
            return

        for item in selected_items:
            dataset_name = item.text()
            metadata = self.dataset_manager.get_metadata(dataset_name)
            if not metadata:
                continue

            file_path = metadata.get('file_path')
            if not file_path or not os.path.exists(file_path):
                continue

            # 复制文件
            dst_path = os.path.join(export_dir, os.path.basename(file_path))
            try:
                import shutil
                shutil.copy2(file_path, dst_path)
                self.log_view.append(f"导出成功: {os.path.basename(file_path)}")
            except Exception as e:
                self.log_view.append(f"导出失败: {os.path.basename(file_path)} - {str(e)}")

    def create_processing_tab(self):
        """创建数据处理标签页"""
        processing_tab = QWidget()
        layout = QVBoxLayout(processing_tab)

        # 标题
        title = QLabel("海洋数据处理")
        title_font = QFont("Microsoft YaHei UI", 16, QFont.Bold)
        title.setFont(title_font)
        layout.addWidget(title)

        # 控制面板
        control_panel = QGroupBox("处理设置")
        control_layout = QGridLayout(control_panel)

        # 变量选择区域（可滚动）
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_content = QWidget()
        scroll_area.setMinimumHeight(150)

        # 保存滚动布局为实例变量
        self.scroll_layout = QVBoxLayout(scroll_content)
        scroll_content.setLayout(self.scroll_layout)

        scroll_area.setWidget(scroll_content)
        control_layout.addWidget(scroll_area, 0, 0, 1, 2)

        # 添加变量按钮
        self.add_var_btn = QPushButton("添加变量")
        self.add_var_btn.clicked.connect(self.add_variable_selector)  # 修复连接方式
        control_layout.addWidget(self.add_var_btn, 1, 0)

        # 移除变量按钮
        self.remove_var_btn = QPushButton("移除最后一个变量")
        self.remove_var_btn.clicked.connect(self.remove_last_variable)
        control_layout.addWidget(self.remove_var_btn, 1, 1)

        # 执行处理按钮
        self.process_btn = QPushButton("执行处理")
        self.process_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.process_btn.clicked.connect(self.execute_processing)
        control_layout.addWidget(self.process_btn, 2, 0, 1, 2)

        layout.addWidget(control_panel)

        # 处理进程区域（改为文本日志）
        process_log_group = QGroupBox("处理进程")
        process_layout = QVBoxLayout(process_log_group)

        self.process_log = QTextEdit()
        self.process_log.setReadOnly(True)
        self.process_log.setStyleSheet("font-family: monospace;")
        process_layout.addWidget(self.process_log)

        layout.addWidget(process_log_group)

        # 初始添加一个变量选择器
        self.variable_selectors = []
        self.add_variable_selector()  # 初始添加一个变量选择器

        self.tab_widget.addTab(processing_tab, "数据处理")

    def add_variable_selector(self):
        """添加一个变量选择器（使用保存的滚动布局）"""
        if not hasattr(self, 'scroll_layout') or self.scroll_layout is None:
            self.process_log.append("错误: 滚动布局未初始化")
            return

        selector_frame = QFrame()
        selector_frame.setFrameShape(QFrame.StyledPanel)
        selector_layout = QGridLayout(selector_frame)

        # 数据集选择 - 黑色字体
        dataset_label = QLabel("数据集:")
        dataset_label.setStyleSheet("color: black;")  # 添加这一行
        selector_layout.addWidget(dataset_label, 0, 0)

        dataset_combo = QComboBox()
        self.populate_dataset_combo(dataset_combo)
        selector_layout.addWidget(dataset_combo, 0, 1)

        # 变量选择 - 黑色字体
        var_label = QLabel("变量:")
        var_label.setStyleSheet("color: black;")  # 添加这一行
        selector_layout.addWidget(var_label, 1, 0)

        var_combo = QComboBox()
        selector_layout.addWidget(var_combo, 1, 1)

        # 时间信息显示 - 黑色字体
        time_label = QLabel("未选择数据集")
        selector_layout.addWidget(time_label, 0, 2, 2, 1)

        # 连接信号
        dataset_combo.currentIndexChanged.connect(
            lambda idx, vc=var_combo, tl=time_label: self.update_var_combo(dataset_combo, vc, tl)
        )

        # 添加到滚动布局
        self.scroll_layout.addWidget(selector_frame)

        # 保存选择器
        self.variable_selectors.append({
            'frame': selector_frame,
            'dataset_combo': dataset_combo,
            'var_combo': var_combo,
            'time_label': time_label
        })

        # 初始更新 - 确保在添加后立即更新
        if dataset_combo.count() > 0:
            self.update_var_combo(dataset_combo, var_combo, time_label)

    def remove_last_variable(self):
        """移除最后一个变量选择器"""
        if len(self.variable_selectors) > 0:
            selector = self.variable_selectors.pop()
            selector['frame'].setParent(None)
            selector['frame'].deleteLater()
            self.process_log.append("已移除一个变量选择器")

            # 如果移除了所有选择器，添加一个新的
            if len(self.variable_selectors) == 0:
                self.process_log.append("已添加一个新的空变量选择器")
                self.add_variable_selector()
        else:
            # 如果已经没有任何选择器，添加一个新的
            self.process_log.append("没有可移除的选择器，已添加一个新的空变量选择器")
            self.add_variable_selector()

    def populate_dataset_combo(self, combo):
        """填充数据集下拉框（只包含有至少21天时间维度的数据集）"""
        combo.clear()
        has_valid_datasets = False

        for dataset_name in self.dataset_manager.list_datasets():
            ds = self.dataset_manager.get_dataset(dataset_name)
            if ds and 'time' in ds.dims and len(ds.time) >= 21:
                combo.addItem(dataset_name, dataset_name)
                has_valid_datasets = True

        if not has_valid_datasets:
            combo.addItem("无符合要求的数据集")
            combo.setEnabled(False)  # 禁用下拉框

    def update_var_combo(self, dataset_combo, var_combo, time_label):
        """更新变量下拉框"""
        dataset_name = dataset_combo.currentData()
        if not dataset_name or dataset_name == "无符合要求的数据集":
            var_combo.clear()
            time_label.setText("未选择有效数据集")
            time_label.setStyleSheet("color: black;")  # 确保黑色字体
            return

        ds = self.dataset_manager.get_dataset(dataset_name)
        if not ds:
            var_combo.clear()
            time_label.setText("数据集加载失败")
            time_label.setStyleSheet("color: black;")  # 确保黑色字体
            return

        # 更新时间信息 - 黑色字体
        time_len = len(ds.time)
        start_date = np.datetime_as_string(ds.time.values[0], unit='D')
        end_date = np.datetime_as_string(ds.time.values[-1], unit='D')
        time_label.setText(f"{start_date} 至 {end_date} ({time_len}天)")
        time_label.setStyleSheet("color: black;")  # 确保黑色字体

        # 更新变量列表 - 黑色字体
        var_combo.clear()
        variables = self.dataset_manager.get_variables(dataset_name)
        for var in variables:
            var_combo.addItem(var)

        if var_combo.count() > 0:
            var_combo.setCurrentIndex(0)

    def execute_processing(self):
        """执行处理过程"""
        # 清空日志
        self.process_log.clear()

        # 添加处理开始时间
        start_time = datetime.datetime.now()
        self.process_log.append(f"开始处理时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.process_log.append("-" * 50)

        # 获取所有选择的变量
        selected_vars = []
        for selector in self.variable_selectors:
            var_name = selector['var_combo'].currentText().strip()
            if var_name and var_name != "请选择变量":
                selected_vars.append(var_name)
                self.process_log.append(f"添加变量: {var_name}")

        if not selected_vars:
            self.process_log.append("错误: 没有选择有效的变量")
            return

        self.process_log.append("-" * 50)
        self.process_log.append(f"处理变量: {', '.join(selected_vars)}")

        # 创建保存.npy文件的文件夹
        base_output_folder = self.output_dir
        if not os.path.exists(base_output_folder):
            os.makedirs(base_output_folder)
            self.process_log.append(f"创建基础输出文件夹: {base_output_folder}")

        # 创建land_mask文件夹（如果不存在）
        land_mask_folder = "land_mask"
        os.makedirs(land_mask_folder, exist_ok=True)

        # 处理每个变量
        processed_vars = []
        skipped_vars = []

        for var_name in selected_vars:
            self.process_log.append(f"处理变量: {var_name}")
            QApplication.processEvents()

            # 检查是否已经处理过
            var_folder = os.path.join(self.output_dir, var_name)
            if os.path.exists(var_folder) and os.listdir(var_folder):
                self.process_log.append(f"变量 '{var_name}' 已经处理过，跳过")
                skipped_vars.append(var_name)
                continue

            # 创建变量专用文件夹
            os.makedirs(var_folder, exist_ok=True)

            # 查找包含此变量的数据集
            found = False
            for dataset_name in self.dataset_manager.list_datasets():
                ds = self.dataset_manager.get_dataset(dataset_name)
                if ds and var_name in ds.data_vars:
                    found = True
                    self.process_log.append(f"在数据集 '{dataset_name}' 中找到变量 '{var_name}'")

                    # 预处理变量
                    result, spatial_size = self.preprocess_variable(ds, var_name)

                    if result is not None:
                        # 第一步: 保存原始数据到变量文件夹
                        step1_folder = os.path.join(var_folder, "step1_preprocessed")
                        step1_output = self.save_preprocessed_data(result, var_name, step1_folder)

                        # 第二步: 数据翻转
                        step2_folder = os.path.join(var_folder, "step2_turned")
                        step2_output = self.flip_data(var_name, step1_output, step2_folder)

                        # 第三步: 数据插值（如果需要）
                        step3_folder = os.path.join(var_folder, "step3_processed")
                        if spatial_size != 80:  # 如果维度不是80×80，则进行插值
                            step3_output = self.interpolate_data(var_name, step2_output, step3_folder, spatial_size)
                        else:
                            self.process_log.append(f"变量 '{var_name}' 已经是80×80尺寸，跳过插值步骤")
                            step3_output = self.apply_land_mask(var_name, step2_output, step3_folder)

                        # 第四步: 计算偏差数据
                        step4_folder = os.path.join(var_folder, "step4_deta")
                        step4_output = self.compute_deta_data(var_name, step3_output, step4_folder)

                        # 第五步: 区域数据分割
                        step5_folder = os.path.join(var_folder, "step5_sliced")
                        os.makedirs(step5_folder, exist_ok=True)

                        # 对完整数据进行分割
                        self.slice_data(
                            input_folder=step3_output,
                            output_folder=os.path.join(step5_folder, "processed")
                        )

                        # 对偏差数据进行分割
                        self.slice_data(
                            input_folder=step4_output,
                            output_folder=os.path.join(step5_folder, "deta")
                        )

                        # 对均值数据进行分割
                        mean_file = self.get_mean_file_path(var_name)
                        if mean_file:
                            self.slice_mean_data(
                                mean_file=mean_file,
                                output_folder=os.path.join(step5_folder, "mean")
                            )
                        else:
                            self.process_log.append(f"警告: 找不到 {var_name} 的均值文件，跳过均值分割")

                        # 特殊处理：对SSD变量进行VMD分解
                        if var_name.lower() in ["dos"]:
                            self.process_log.append(f"检测到SSD变量，开始VMD分解处理...")
                            self.perform_vmd_decomposition(var_name, step5_folder)

                        processed_vars.append(var_name)
                    break

            if not found:
                self.process_log.append(f"警告: 未找到包含变量 '{var_name}' 的数据集")

        # 处理陆地掩码数据（只执行一次）
        mask_file = os.path.join(land_mask_folder, "land0ocean1_min.npy")
        output_folder = os.path.join(land_mask_folder, "step5_sliced")

        if os.path.exists(output_folder) and os.listdir(output_folder):
            self.process_log.append(f"陆地掩码已分割过，跳过: {output_folder}")
        else:
            self.slice_land_mask_data(
                mask_file=mask_file,
                output_folder=output_folder
            )

        # 添加处理摘要
        end_time = datetime.datetime.now()
        duration = end_time - start_time

        self.process_log.append("-" * 50)
        self.process_log.append("处理摘要:")
        self.process_log.append(f" - 处理变量数量: {len(selected_vars)}")
        self.process_log.append(f" - 成功处理: {len(processed_vars)} 个变量")
        self.process_log.append(f" - 跳过处理: {len(skipped_vars)} 个变量")
        self.process_log.append(f" - 输出文件夹: {base_output_folder}")
        self.process_log.append(f" - 开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.process_log.append(f" - 结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.process_log.append(f" - 处理时长: {duration}")

        if processed_vars:
            self.process_log.append("处理成功完成!")
        else:
            self.process_log.append("处理完成，但没有处理任何新变量")

    def preprocess_variable(self, dataset, var_name):
        """预处理变量数据：处理缺失值和维度"""
        # 获取变量数据
        da = dataset[var_name]

        # 处理缺失值
        if hasattr(da.values, 'filled'):
            filled_data = da.values.filled(0)
        else:
            filled_data = np.nan_to_num(da.values, nan=0)

        # 记录原始形状
        original_shape = filled_data.shape
        self.process_log.append(f"原始数据形状: {original_shape}")

        # 根据维度进行处理
        spatial_size = None
        try:
            if len(original_shape) == 4:  # 四维数据（通常为time, depth/z, lat, lon）
                if original_shape[1] == 1:
                    # 移除大小为1的第二维度
                    filled_data = filled_data.squeeze(axis=1)
                    self.process_log.append(f"移除大小为1的第二维度 -> {filled_data.shape}")
                else:
                    # 四维但第二维度大于1，只取第一个切片（深度0）
                    filled_data = filled_data[:, 0, :, :]
                    self.process_log.append(f"只取第二维度的第一个切片 -> {filled_data.shape}")
                # 获取空间维度大小
                lat_size = filled_data.shape[1]
                lon_size = filled_data.shape[2]
                if lat_size == lon_size:
                    spatial_size = lat_size
                else:
                    spatial_size = min(lat_size, lon_size)
                    self.process_log.append(f"使用最小维度作为空间大小: {spatial_size}")
            elif len(original_shape) == 3:  # 三维数据（通常为time, lat, lon）
                # 保持不变
                self.process_log.append(f"三维数据，保持原状")
                lat_size = filled_data.shape[1]
                lon_size = filled_data.shape[2]
                if lat_size == lon_size:
                    spatial_size = lat_size
                else:
                    spatial_size = min(lat_size, lon_size)
                    self.process_log.append(f"使用最小维度作为空间大小: {spatial_size}")
            elif len(original_shape) == 2:  # 二维数据
                # 添加一个新的时间维度（假设是单时间步数据）
                filled_data = filled_data[np.newaxis, :, :]
                self.process_log.append(f"二维数据，添加时间维度 -> {filled_data.shape}")
                # 对于二维数据，假设为正方形
                spatial_size = filled_data.shape[1]
            else:
                self.process_log.append(f"错误：不支持的数据维度 {len(original_shape)}")
                return None, None
        except Exception as e:
            self.process_log.append(f"处理维度错误: {str(e)}")
            return None, None

        # 检查处理后是否为三维数据（时间, 纬度, 经度）
        if len(filled_data.shape) != 3:
            self.process_log.append(f"错误：处理后的数据维度应为3，实际为{len(filled_data.shape)}")
            return None, None

        return filled_data, spatial_size

    def save_preprocessed_data(self, data, var_name, base_folder):
        """保存预处理数据到临时文件夹"""
        # 创建变量特定的输出文件夹
        step1_folder = os.path.join(base_folder, var_name, "step1_temporary")
        if not os.path.exists(step1_folder):
            os.makedirs(step1_folder)
            self.process_log.append(f"创建临时文件夹: {step1_folder}")

        # 按天数分割数据
        num_days = data.shape[0]
        self.process_log.append(f"按天数分割数据 (共 {num_days} 天)")

        for day in range(num_days):
            # 获取每天的数据
            day_data = data[day]

            # 保存为.npy文件
            output_file = os.path.join(step1_folder, f"day_{day + 1:03d}.npy")
            np.save(output_file, day_data)

            # 每处理10%的数据记录一次进度
            if day % max(1, num_days // 10) == 0:
                progress = (day + 1) / num_days * 100
                self.process_log.append(f"已处理 {day + 1}/{num_days} 天 ({progress:.1f}%)")
                QApplication.processEvents()

        self.process_log.append(f"成功保存 {num_days} 天的数据到 {step1_folder}")
        return step1_folder

    def flip_array(self, array):
        """翻转二维数组（先旋转再镜像）"""
        # 按行进行逆序切片（上下翻转）
        reversed_rows = array[::-1]

        flipped_array = reversed_rows

        # # 按列进行逆序切片（左右镜像）  2024年前的数据需要进行镜像，2025年后的数据不用进行镜像
        # flipped_array = [row[::-1] for row in reversed_rows]

        return np.array(flipped_array)

    def get_day_number(self, file_name):
        """从文件名中提取天数编号"""
        try:
            # 文件名格式: day_001.npy
            day_str = file_name.split('_')[1].split('.')[0]
            return int(day_str)
        except:
            return 0

    def flip_data(self, var_name, input_folder, output_folder):
        """执行第二步数据翻转"""
        self.process_log.append(f"步骤2: 开始数据翻转处理 {var_name}...")
        QApplication.processEvents()

        # 检查输入文件夹
        if not os.path.exists(input_folder):
            self.process_log.append(f"错误: 输入文件夹不存在: {input_folder}")
            return output_folder

        # 获取所有.npy文件
        files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]
        if not files:
            self.process_log.append(f"警告: {input_folder} 中没有找到.npy文件")
            return output_folder

        # 按天数排序文件
        files.sort(key=self.get_day_number)

        # 创建输出文件夹
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            self.process_log.append(f"创建翻转数据文件夹: {output_folder}")

        # 处理每个文件
        num_files = len(files)
        for idx, file in enumerate(files):
            # 加载文件
            file_path = os.path.join(input_folder, file)
            try:
                day_data = np.load(file_path)
            except Exception as e:
                self.process_log.append(f"加载文件错误 {file_path}: {str(e)}")
                continue

            # 执行翻转
            flipped_data = self.flip_array(day_data)

            # 保存翻转后的数据
            output_path = os.path.join(output_folder, file)
            np.save(output_path, flipped_data)

            # 更新进度
            if idx % max(1, num_files // 10) == 0:
                progress = (idx + 1) / num_files * 100
                self.process_log.append(f"已翻转 {idx + 1}/{num_files} 天 ({progress:.1f}%)")
                QApplication.processEvents()

        # 清理临时文件（可选）
        try:
            shutil.rmtree(input_folder)
            self.process_log.append(f"已清理临时文件夹: {input_folder}")
        except Exception as e:
            self.process_log.append(f"清理临时文件夹错误: {str(e)}")

        self.process_log.append(f"成功翻转并保存 {num_files} 天的数据到 {output_folder}")
        return output_folder

    def interpolate_data(self, var_name, input_folder, output_folder, original_size):
        """执行第三步：数据插值，统一为80×80"""
        self.process_log.append(f"步骤3: 开始数据插值处理 {var_name}...")
        QApplication.processEvents()

        # 检查输入文件夹
        if not os.path.exists(input_folder):
            self.process_log.append(f"错误: 输入文件夹不存在: {input_folder}")
            return output_folder

        # 获取所有.npy文件
        files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]
        if not files:
            self.process_log.append(f"警告: {input_folder} 中没有找到.npy文件")
            return output_folder

        # 按天数排序文件
        files.sort(key=self.get_day_number)

        # 创建输出文件夹
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            self.process_log.append(f"创建插值数据文件夹: {output_folder}")

        # 加载统一的陆地掩码文件
        mask_file = self.get_mask_file_path()
        if not mask_file or not os.path.exists(mask_file):
            self.process_log.append(f"错误: 找不到掩码文件: {mask_file}")
            return output_folder

        try:
            land_mask = np.load(mask_file)
            land_mask = land_mask.astype(np.float32)
            self.process_log.append(f"加载掩码文件: {mask_file}")
        except Exception as e:
            self.process_log.append(f"加载掩码文件错误: {str(e)}")
            return output_folder

        # 确保掩码尺寸为80×80
        if land_mask.shape != (80, 80):
            self.process_log.append(f"警告: 掩码文件尺寸为 {land_mask.shape}，需要80×80")
            return output_folder

        # 处理每个文件
        num_files = len(files)
        for idx, file in enumerate(files):
            # 加载文件
            file_path = os.path.join(input_folder, file)
            try:
                data = np.load(file_path)
            except Exception as e:
                self.process_log.append(f"加载文件错误 {file_path}: {str(e)}")
                continue

            # 定义原始网格
            x = np.linspace(0, original_size - 1, original_size)
            y = np.linspace(0, original_size - 1, original_size)
            xv, yv = np.meshgrid(x, y)

            # 定义目标网格
            x_new = np.linspace(0, original_size - 1, 80)
            y_new = np.linspace(0, original_size - 1, 80)
            xv_new, yv_new = np.meshgrid(x_new, y_new)

            # 扁平化原始数据用于插值
            points = np.vstack((xv.ravel(), yv.ravel())).T
            values = data.ravel()

            # 第一步：进行初始插值
            data_interp = griddata(points, values, (xv_new, yv_new), method='nearest')
            data_interp = np.nan_to_num(data_interp, nan=0)  # 处理NaN值

            # 第二步：识别问题区域 - 掩码海洋(1)但当前陆地(0)
            problem_areas = (land_mask > 0.5) & (data_interp < 1e-6)  # 阈值避免浮点误差

            # 如果有需要修复的区域
            if np.any(problem_areas):
                # 准备专门修复这些区域的插值点
                # 只使用海洋有效点（原始数据值>0）
                ocean_points = []
                ocean_values = []

                # 收集所有原始海洋点
                for i_x in range(original_size):
                    for i_y in range(original_size):
                        if data[i_y, i_x] > 0:  # 有效海洋点
                            ocean_points.append([xv[i_y, i_x], yv[i_y, i_x]])
                            ocean_values.append(data[i_y, i_x])

                if ocean_points:
                    ocean_points = np.array(ocean_points)
                    ocean_values = np.array(ocean_values)

                    # 仅对问题区域进行重新插值
                    repair_values = griddata(
                        ocean_points,
                        ocean_values,
                        (xv_new[problem_areas], yv_new[problem_areas]),
                        method='nearest'
                    )

                    # 修复问题区域
                    data_interp[problem_areas] = repair_values

                # 对于仍然有问题的区域，用海洋平均替代
                if ocean_values.size > 0 and np.any(problem_areas):
                    mean_ocean_value = np.nanmean(ocean_values)
                    still_problem = problem_areas & (data_interp < 1e-6)
                    data_interp[still_problem] = mean_ocean_value

            # 第三步：应用统一掩码
            # 陆地位置强制设为0，海洋位置保留插值结果
            final_data = data_interp * land_mask

            # 保存插值结果
            output_path = os.path.join(output_folder, file)
            np.save(output_path, final_data)

            # 更新进度
            if idx % max(1, num_files // 10) == 0:
                progress = (idx + 1) / num_files * 100
                self.process_log.append(f"已插值 {idx + 1}/{num_files} 天 ({progress:.1f}%)")
                QApplication.processEvents()

        self.process_log.append(f"成功插值并保存 {num_files} 天的数据到 {output_folder}")
        return output_folder

    def apply_land_mask(self, var_name, input_folder, output_folder):
        """对已经是80×80尺寸的数据应用陆地掩码"""
        self.process_log.append(f"步骤3.5: 对 {var_name} 应用陆地掩码...")
        QApplication.processEvents()

        # 检查输入文件夹
        if not os.path.exists(input_folder):
            self.process_log.append(f"错误: 输入文件夹不存在: {input_folder}")
            return output_folder

        # 创建输出文件夹
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            self.process_log.append(f"创建掩码数据文件夹: {output_folder}")

        # 加载统一的陆地掩码文件
        mask_file = self.get_mask_file_path()
        if not mask_file or not os.path.exists(mask_file):
            self.process_log.append(f"错误: 找不到掩码文件: {mask_file}")
            return output_folder

        try:
            land_mask = np.load(mask_file)
            land_mask = land_mask.astype(np.float32)
            self.process_log.append(f"加载掩码文件: {mask_file}")
        except Exception as e:
            self.process_log.append(f"加载掩码文件错误: {str(e)}")
            return output_folder

        # 确保掩码尺寸为80×80
        if land_mask.shape != (80, 80):
            self.process_log.append(f"警告: 掩码文件尺寸为 {land_mask.shape}，需要80×80")
            return output_folder

        # 获取所有.npy文件
        files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]
        if not files:
            self.process_log.append(f"警告: {input_folder} 中没有找到.npy文件")
            return output_folder

        # 按天数排序文件
        files.sort(key=self.get_day_number)

        # 处理每个文件
        num_files = len(files)
        for idx, file in enumerate(files):
            # 加载文件
            file_path = os.path.join(input_folder, file)
            try:
                data = np.load(file_path)
            except Exception as e:
                self.process_log.append(f"加载文件错误 {file_path}: {str(e)}")
                continue

            # 确保数据尺寸为80×80
            if data.shape != (80, 80):
                self.process_log.append(f"警告: 文件 {file} 尺寸为 {data.shape}，不是80×80")
                continue

            # 应用陆地掩码
            masked_data = data * land_mask

            # 保存掩码后的数据
            output_path = os.path.join(output_folder, file)
            np.save(output_path, masked_data)

            # 更新进度
            if idx % max(1, num_files // 10) == 0:
                progress = (idx + 1) / num_files * 100
                self.process_log.append(f"已处理 {idx + 1}/{num_files} 天 ({progress:.1f}%)")
                QApplication.processEvents()

        self.process_log.append(f"成功应用掩码并保存 {num_files} 天的数据到 {output_folder}")
        return output_folder

    def compute_deta_data(self, var_name, input_folder, output_folder):
        """计算偏差数据：每个时间步的数据减去均值"""
        self.process_log.append(f"步骤4: 计算偏差数据 {var_name}...")
        QApplication.processEvents()

        # 检查输入文件夹
        if not os.path.exists(input_folder):
            self.process_log.append(f"错误: 输入文件夹不存在: {input_folder}")
            return output_folder

        # 获取均值文件路径
        mean_file = self.get_mean_file_path(var_name)
        if not mean_file or not os.path.exists(mean_file):
            self.process_log.append(f"错误: 找不到均值文件: {mean_file}")
            return output_folder

        # 加载均值数组
        try:
            mean_array = np.load(mean_file)
            self.process_log.append(f"加载均值文件: {mean_file}")
        except Exception as e:
            self.process_log.append(f"加载均值文件错误: {str(e)}")
            return output_folder

        # 创建输出文件夹
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
            self.process_log.append(f"创建偏差数据文件夹: {output_folder}")

        # 获取所有.npy文件
        files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]
        if not files:
            self.process_log.append(f"警告: {input_folder} 中没有找到.npy文件")
            return output_folder

        # 按天数排序文件
        files.sort(key=self.get_day_number)

        # 处理每个文件
        num_files = len(files)
        for idx, file in enumerate(files):
            # 加载文件
            file_path = os.path.join(input_folder, file)
            try:
                current_data = np.load(file_path)
            except Exception as e:
                self.process_log.append(f"加载文件错误 {file_path}: {str(e)}")
                continue

            # 计算偏差：当前数据减去均值
            deta_data = current_data - mean_array

            # 保存偏差数据
            output_path = os.path.join(output_folder, file)
            np.save(output_path, deta_data)

            # 更新进度
            if idx % max(1, num_files // 10) == 0:
                progress = (idx + 1) / num_files * 100
                self.process_log.append(f"已处理 {idx + 1}/{num_files} 天 ({progress:.1f}%)")
                QApplication.processEvents()

        self.process_log.append(f"成功计算并保存 {num_files} 天的偏差数据到 {output_folder}")
        return output_folder

    def get_mask_file_path(self):
        """获取掩码文件路径"""
        return "G:/JSTARS投稿/BOHAI/5_1_land0ocean1/land0ocean1_min.npy"

    def get_mean_file_path(self, var_name):
        """获取均值文件路径"""
        # 变量名到实际文件名映射
        name_map = {
            "analysed_sst": "sst_avg_array_80_min.npy",
            "sos": "sss_avg_array_80_min.npy",
            "dos": "ssd_avg_array_80_min.npy",
        }
        fname = name_map.get(var_name, f"{var_name}_avg_array_80_min.npy")
        path = f"G:/JSTARS投稿/BOHAI/5_3_AVG_min/{fname}"
        if os.path.exists(path):
            return path
        # 再试试4_AVG目录
        path2 = f"G:/JSTARS投稿/BOHAI/4_AVG/{fname.replace('_min', '')}"
        if os.path.exists(path2):
            return path2
        return None

    # 修改数据分割方法 - 添加输出路径参数
    def slice_data(self, input_folder, output_folder):
        """对数据进行区域分割"""
        self.process_log.append(f"步骤5: 区域数据分割 ({os.path.basename(input_folder)})")
        QApplication.processEvents()

        # 确保输入文件夹存在
        if not os.path.exists(input_folder):
            self.process_log.append(f"错误: 输入文件夹不存在: {input_folder}")
            return

        # 创建输出文件夹
        os.makedirs(output_folder, exist_ok=True)
        self.process_log.append(f"创建分割数据文件夹: {output_folder}")

        # 获取所有.npy文件
        files = [f for f in os.listdir(input_folder) if f.endswith('.npy')]
        if not files:
            self.process_log.append(f"警告: {input_folder} 中没有找到.npy文件")
            return

        # 按天数排序文件
        files.sort(key=self.get_day_number)

        # 处理每个文件
        num_files = len(files)
        for idx, file in enumerate(files):
            # 加载文件
            file_path = os.path.join(input_folder, file)
            try:
                data = np.load(file_path)
            except Exception as e:
                self.process_log.append(f"加载文件错误 {file_path}: {str(e)}")
                continue

            # 确保数据尺寸为80×80
            if data.shape != (80, 80):
                self.process_log.append(f"警告: 文件 {file} 尺寸为 {data.shape}，不是80×80")
                continue

            # 分割数据为8×8块
            for row in range(10):  # 80/8=10
                for col in range(10):
                    # 提取8×8块
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8]

                    # 创建子文件夹
                    subfolder = os.path.join(output_folder, f"{row}_{col}")
                    os.makedirs(subfolder, exist_ok=True)

                    # 保存块数据
                    block_file = os.path.join(subfolder, file)
                    np.save(block_file, block)

            # 更新进度
            if idx % max(1, num_files // 10) == 0:
                progress = (idx + 1) / num_files * 100
                self.process_log.append(f"已分割 {idx + 1}/{num_files} 天 ({progress:.1f}%)")
                QApplication.processEvents()

        self.process_log.append(f"成功分割 {num_files} 天的数据到 {output_folder}")

    def slice_mean_data(self, mean_file, output_folder):
        """对均值数据进行区域分割"""
        self.process_log.append(f"步骤5: 均值数据分割 ({os.path.basename(mean_file)})")
        QApplication.processEvents()

        # 检查均值文件是否存在
        if not os.path.exists(mean_file):
            self.process_log.append(f"错误: 均值文件不存在: {mean_file}")
            return

        # 加载均值数组
        try:
            mean_data = np.load(mean_file)
            self.process_log.append(f"加载均值文件: {mean_file}")
        except Exception as e:
            self.process_log.append(f"加载均值文件错误: {str(e)}")
            return

        # 确保数据尺寸为80×80
        if mean_data.shape != (80, 80):
            self.process_log.append(f"警告: 均值文件尺寸为 {mean_data.shape}，不是80×80")
            return

        # 创建输出文件夹
        os.makedirs(output_folder, exist_ok=True)
        self.process_log.append(f"创建均值分割数据文件夹: {output_folder}")

        # 分割数据为8×8块
        for row in range(10):  # 80/8=10
            for col in range(10):
                # 提取8×8块
                block = mean_data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8]

                # 保存块数据
                block_file = os.path.join(output_folder, f"{row}_{col}.npy")
                np.save(block_file, block)

        self.process_log.append(f"成功分割均值数据到 {output_folder}")

    def slice_land_mask_data(self, mask_file, output_folder):
        """对陆地掩码数据进行区域分割"""
        self.process_log.append(f"步骤5: 陆地掩码数据分割 ({os.path.basename(mask_file)})")
        QApplication.processEvents()

        # 检查掩码文件是否存在
        if not os.path.exists(mask_file):
            self.process_log.append(f"错误: 掩码文件不存在: {mask_file}")
            return

        # 加载陆地掩码数组
        try:
            land_mask = np.load(mask_file)
            self.process_log.append(f"加载掩码文件: {mask_file}")
        except Exception as e:
            self.process_log.append(f"加载掩码文件错误: {str(e)}")
            return

        # 确保数据尺寸为80×80
        if land_mask.shape != (80, 80):
            self.process_log.append(f"警告: 掩码文件尺寸为 {land_mask.shape}，不是80×80")
            return

        # 创建输出文件夹
        os.makedirs(output_folder, exist_ok=True)
        self.process_log.append(f"创建陆地掩码分割数据文件夹: {output_folder}")

        # 分割数据为8×8块
        for row in range(10):  # 80/8=10
            for col in range(10):
                # 提取8×8块
                block = land_mask[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8]

                # 保存块数据
                block_file = os.path.join(output_folder, f"{row}_{col}.npy")
                np.save(block_file, block)

        self.process_log.append(f"成功分割陆地掩码数据到 {output_folder}")

    def perform_vmd_decomposition(self, var_name, base_folder):
        """对SSD变量进行VMD分解和切片保存"""
        self.process_log.append(f"开始对 {var_name} 进行VMD分解...")
        QApplication.processEvents()

        # 定义VMD参数
        K = 3  # 分解模态数
        alpha = 0.2  # 带宽参数
        tau = 0.2  # 时间步长
        DC = 0  # 是否包含直流分量
        init = 1  # 初始化中心频率
        tol = 1e-9  # 收敛容差

        # 输入文件夹：偏差数据分割后的文件夹
        deta_folder = os.path.join(base_folder, "deta")

        # 输出文件夹：VMD分解结果
        vmd_folder = os.path.join(base_folder, "vmd")
        os.makedirs(vmd_folder, exist_ok=True)

        # 遍历所有分割块（每个小块区域）
        for block_folder in os.listdir(deta_folder):
            block_path = os.path.join(deta_folder, block_folder)
            if not os.path.isdir(block_path):
                continue

            self.process_log.append(f"处理块: {block_folder}")
            QApplication.processEvents()

            # 读取该块的所有天数数据
            files = [f for f in os.listdir(block_path) if f.endswith('.npy')]
            files.sort(key=self.get_day_number)

            # 获取总天数
            total_days = len(files)
            if total_days == 0:
                continue

            # 初始化数据数组
            data = np.zeros((total_days, 8, 8))  # 每个块是8x8

            # 加载所有数据
            for idx, file in enumerate(files):
                file_path = os.path.join(block_path, file)
                day_data = np.load(file_path)
                data[idx] = day_data

            # 检查是否全为0（陆地）
            if np.all(data == 0):
                self.process_log.append(f"块 {block_folder} 全为陆地，跳过VMD分解")
                continue

            # 创建模态数组
            modes = np.zeros((K, total_days, 8, 8))

            # 对每个空间点进行VMD分解
            for i in range(8):  # 高度
                for j in range(8):  # 宽度
                    signal = data[:, i, j]

                    # 如果该点全为0（陆地），跳过分解
                    if np.all(signal == 0):
                        for k in range(K):
                            modes[k, :, i, j] = 0
                        continue

                    # 使用vmdpy库的VMD函数进行分解
                    try:
                        # 执行VMD分解
                        u, u_hat, omega = VMD(signal, alpha, tau, K, DC, init, tol)

                        # 检查返回的模态长度
                        for k in range(K):
                            if len(u[k]) != total_days:
                                # 使用线性插值将模态信号扩展到原始长度
                                original_indices = np.arange(len(u[k]))
                                new_indices = np.linspace(0, len(u[k]) - 1, total_days)
                                interpolator = interp1d(original_indices, u[k], kind='linear', fill_value="extrapolate")
                                modes[k, :, i, j] = interpolator(new_indices)
                            else:
                                modes[k, :, i, j] = u[k]
                    except Exception as e:
                        self.process_log.append(f"VMD分解错误 (位置 {i},{j}): {str(e)}")
                        # 如果分解失败，使用原始信号作为模态
                        for k in range(K):
                            modes[k, :, i, j] = signal

            # 保存分解结果
            for k in range(K):
                # 创建模态文件夹
                mode_folder = os.path.join(vmd_folder, f"mode_{k + 1}")
                os.makedirs(mode_folder, exist_ok=True)

                # 创建块文件夹
                block_mode_folder = os.path.join(mode_folder, block_folder)
                os.makedirs(block_mode_folder, exist_ok=True)

                # 保存该模态的数据
                mode_data = modes[k]
                for day in range(total_days):
                    output_file = os.path.join(block_mode_folder, f"day_{day + 1:03d}.npy")
                    np.save(output_file, mode_data[day])

        self.process_log.append(f"完成 {var_name} 的VMD分解")

    def create_help_tab(self):
        """创建帮助标签页 - 优化后的深色主题版本"""
        help_tab = QWidget()
        layout = QVBoxLayout(help_tab)

        # 设置对象名用于样式控制
        help_tab.setObjectName("helpTab")

        # 标题 - 使用白色文字
        title = QLabel("海洋数据监测预报系统 - 帮助中心")
        title.setObjectName("helpTitle")
        title_font = QFont("Microsoft YaHei UI", 18, QFont.Bold)
        title.setFont(title_font)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #ffffff;")  # 白色文字
        layout.addWidget(title)

        # 制表符容器
        help_tabs = QTabWidget()
        help_tabs.setObjectName("helpTabs")
        help_tab_font = QFont("Microsoft YaHei UI", 16, QFont.Bold)
        help_tabs.setFont(help_tab_font)
        help_tabs.setStyleSheet("""
            QTabBar::tab {
                font-size: 20px;
                padding: 12px 24px;
                min-height: 28px;
            }
        """)

        # 1. 快速入门
        quick_start = QScrollArea()
        quick_start.setObjectName("quickStartScroll")
        quick_start.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("quickStartContent")
        content.setStyleSheet("background-color: #0d334d;")  # 深蓝色背景
        qs_layout = QVBoxLayout(content)
        qs_layout.setSpacing(15)
        qs_layout.setContentsMargins(15, 15, 15, 15)  # 增加内边距

        # 添加系统概览 - 使用白色文字
        overview = QLabel("""
        <style>
        body, p, li { font-size: 24px; line-height: 1.6; }
        h2 { font-size: 36px; }
        h3 { font-size: 30px; }
        </style>
        <h2 style="color:#ffffff;">系统概览</h2>
        <p style="color:#eeeeee;">海洋数据监测预报系统集成了Copernicus海洋数据服务，提供从数据获取、处理到预测分析的全流程解决方案。
        系统包含以下核心功能模块：</p>
        <ul style="color:#eeeeee;">
            <li><b>数据下载</b>：从Copernicus海洋服务获取多源海洋数据</li>
            <li><b>监测分析</b>：实时和历史数据可视化分析</li>
            <li><b>数据处理</b>：数据预处理、质量控制和特征提取</li>
            <li><b>模型预测</b>：基于AI模型的7天海洋参数预测</li>
        </ul>
        """)
        overview.setTextFormat(Qt.RichText)
        overview.setObjectName("quickStartOverview")
        qs_layout.addWidget(overview)

        # 详细操作指南 - 使用白色文字
        guide = QLabel("""
        <h2 style="color:#ffffff;font-size:36px;">详细操作指南</h2>

        <h3 style="color:#5dc9e2;font-size:30px;">1. 数据下载</h3>
        <ol style="color:#eeeeee;font-size:24px;">
            <li>在"数据下载"标签页选择数据集（如海表温度、盐度等）</li>
            <li>设置时间范围（系统自动填充推荐范围）</li>
            <li>调整空间范围（默认渤海区域）</li>
            <li>选择需要下载的变量（核心变量默认选中）</li>
            <li>配置输出目录和文件名格式</li>
            <li>点击"开始下载"按钮</li>
            <li>首次使用需输入Copernicus Marine账户信息</li>
        </ol>
        <p style="color:#eeeeee;font-size:24px;"><b>提示：</b>下载完成后数据会自动加载到系统中</p>

        <h3 style="color:#5dc9e2;font-size:30px;">2. 监测分析</h3>
        <ol style="color:#eeeeee;font-size:24px;">
            <li>在左侧面板选择已加载的数据极</li>
            <li>选择要分析的变量（如海表温度）</li>
            <li>切换空间视图/时间序列视图：</li>
            <ul>
                <li><b>空间视图</b>：展示地理分布，可使用时间滑块查看不同时间点</li>
                <li><b>时间序列</b>：展示特定位置随时间变化</li>
            </ul>
            <li>使用经纬度输入框精确定位位置</li>
            <li>启用"实时监测"功能获取最新数据反演结果</li>
        </ol>

        <h3 style="color:#5dc9e2;font-size:30px;">3. 数据处理</h3>
        <ol style="color:#eeeeee;font-size:24px;">
            <li>添加要处理的变量（可同时处理多个变量）</li>
            <li>系统自动检测有效日期和区域</极>
            <li>点击"执行处理"按钮启动处理流程</li>
            <li>处理步骤：</li>
            <ul>
                <li>数据预处理：处理缺失值和维度</li>
                <li>数据翻转：标准化数据方向</li>
                <li>数据插值：统一为80×80网格</li>
                <li>偏差计算：生成deta数据</li>
                <li>区域分割：划分10×10区域块</li>
            </ul>
            <li>处理日志显示在下方面板</li>
        </ol>

        <h3 style="color:#5dc9e2;font-size:30px;">4. 模型预测</h3>
        <ol style="color:#eeeeee;font-size:24px;">
            <li>选择变量组（海表温度/盐度/密度 或 叶绿素/溶解氧/初级生产力）</li>
            <li>系统自动扫描可用日期和有效区域</li>
            <li>点击"执行全区域预测"启动预测</li>
            <li>预测完成后：</li>
            <ul>
                <li>使用时间滑块查看7天预测结果</li>
                <li>不同变量显示在标签页中</li>
                <li>可保存预测结果</li>
            </ul>
            <li>现象分析功能：输入问题，获取基于预测数据的专业分析</li>
        </ol>

        <h3 style="color:#5dc9e2;font-size:30px;">5. 数据管理</h3>
        <ul style="color:#eeeeee;font-size:24px;">
            <li>左侧数据集面板展示所有加载的数据集</li>
            <li>右键菜单可删除或导出数据集</li>
            <li>点击数据集查看元数据和变量列表</li>
            <li>点击变量自动更新可视化</li>
        </ul>
        """)
        guide.setTextFormat(Qt.RichText)
        guide.setObjectName("quickStartGuide")
        qs_layout.addWidget(guide)

        quick_start.setWidget(content)
        help_tabs.addTab(quick_start, "快速入门")

        # 2. 数据来源
        data_source = QScrollArea()
        data_source.setObjectName("dataSourceScroll")
        data_source.setWidgetResizable(True)
        ds_content = QWidget()
        ds_content.setObjectName("dataSourceContent")
        ds_content.setStyleSheet("background-color: #0d334d;")  # 深蓝色背景
        ds_layout = QVBoxLayout(ds_content)
        ds_layout.setSpacing(20)
        ds_layout.setContentsMargins(15, 15, 15, 15)  # 增加内边距

        # 添加数据来源标题 - 使用白色文字
        ds_title = QLabel("<h2 style='color:#ffffff;font-size:36px;'>数据来源详情</h2>")
        ds_title.setTextFormat(Qt.RichText)
        ds_title.setObjectName("dataSourceTitle")
        ds_layout.addWidget(ds_title)

        # 添加数据说明 - 使用浅灰色文字
        desc = QLabel("""
        <p style="color:#eeeeee;font-size:24px;">所有数据均来自欧盟哥白尼海洋环境监测服务(Copernicus Marine Service)，
        提供近实时和历史海洋数据产品，涵盖物理、生物地球化学等多学科参数。</p>
        """)
        desc.setTextFormat(Qt.RichText)
        desc.setObjectName("dataSourceDesc")
        ds_layout.addWidget(desc)

        # 根据DATASETS创建详细数据来源信息 - 使用白色文字
        for ds_name, ds_info in self.DATASETS.items():
            # 创建数据集分组框
            ds_group = QGroupBox(ds_name)
            ds_group.setObjectName("datasetGroup")
            ds_group.setStyleSheet("""
                QGroupBox {
                    border: 1px solid #5dc9e2;
                    border-radius: 8px;
                    color: #ffffff;
                    font-weight: bold;
                }
                QGroupBox::title {
                    color: #ffffff;
                }
            """)
            ds_group_layout = QVBoxLayout(ds_group)
            ds_group_layout.setSpacing(8)
            ds_group_layout.setContentsMargins(10, 15, 10, 10)  # 增加内边距

            # 数据集ID - 使用浅蓝色文字
            id_label = QLabel(
                f"<b style='color:#5dc9e2;font-size:24px;'>数据集ID:</b> <span style='color:#eeeeee;font-size:24px;'>{ds_info['id']}</span>")
            id_label.setTextFormat(Qt.RichText)
            id_label.setObjectName("datasetID")
            ds_group_layout.addWidget(id_label)

            # 时间范围 - 使用浅蓝色文字
            if "1993" in ds_name or "2022" in ds_name:
                if "盐度/密度(1993-2023)" in ds_name:
                    time_str = "1993.01.01 - 2023.12.31"
                elif "生物地球化学预报（1993-2022）" in ds_name:
                    time_str = "1993.01.01 - 2022.12.31"
                else:
                    try:
                        start_year = ds_name.split("(")[1].split("-")[0]
                        end_year = ds_name.split("-")[1].split(")")[0]
                        time_str = f"{start_year}.01.01 - {end_year}.12.31"
                    except:
                        time_str = "实时更新（每天自动获取最新数据）"
            else:
                time_str = "实时更新（每天自动获取最新数据）"

            time_label = QLabel(
                f"<b style='color:#5dc9e2;font-size:24px;'>时间范围:</b> <span style='color:#eeeeee;font-size:24px;'>{time_str}</span>")
            time_label.setTextFormat(Qt.RichText)
            time_label.setObjectName("datasetTime")
            ds_group_layout.addWidget(time_label)

            # 核心变量 - 使用浅蓝色文字
            core_vars = QLabel("<b style='color:#5dc9e2;font-size:24px;'>核心变量:</b>")
            core_vars.setTextFormat(Qt.RichText)
            core_vars.setObjectName("coreVarsTitle")
            ds_group_layout.addWidget(core_vars)

            # 添加核心变量描述 - 使用浅灰色文字
            for var in ds_info['core_variables']:
                var_desc = ds_info['descriptions'].get(var, var)
                var_label = QLabel(f"<span style='color:#eeeeee;'>&nbsp;&nbsp;&nbsp;• {var}: {var_desc}</span>")
                var_label.setTextFormat(Qt.RichText)
                var_label.setObjectName("coreVarItem")
                ds_group_layout.addWidget(var_label)

            # 其他变量 - 使用浅蓝色文字
            if ds_info['other_variables']:
                other_vars = QLabel("<b style='color:#5dc9e2;font-size:24px;'>其他变量:</b>")
                other_vars.setTextFormat(Qt.RichText)
                other_vars.setObjectName("otherVarsTitle")
                ds_group_layout.addWidget(other_vars)

                # 添加其他变量描述 - 使用浅灰色文字
                for var in ds_info['other_variables']:
                    var_desc = ds_info['descriptions'].get(var, var)
                    var_label = QLabel(f"<span style='color:#eeeeee;'>&nbsp;&nbsp;&nbsp;• {var}: {var_desc}</span>")
                    var_label.setTextFormat(Qt.RichText)
                    var_label.setObjectName("otherVarItem")
                    ds_group_layout.addWidget(var_label)

            # 产品描述 - 使用浅蓝色文字
            desc_label = QLabel("<b style='color:#5dc9e2;font-size:24px;'>产品描述:</b>")
            desc_label.setTextFormat(Qt.RichText)
            desc_label.setObjectName("datasetDescTitle")
            ds_group_layout.addWidget(desc_label)

            # 添加特定描述 - 使用浅灰色文字
            description_text = ""
            if "温度" in ds_name:
                description_text = "全球海表温度分析产品，基于OSTIA(Operational Sea Surface Temperature and Sea Ice Analysis)系统，融合多源卫星观测数据，提供高质量的海表温度分析。"
            elif "盐度/密度" in ds_name:
                description_text = "全球海表盐度和密度多源融合产品，整合卫星观测、现场测量和模型数据，提供高时空分辨率的盐度和密度分析。"
            elif "生物地球化学" in ds_name:
                description_text = "全球生物地球化学预报产品，基于NEMO-PISCES模型系统，提供叶绿素、溶解氧、初级生产力等关键参数的再分析和预报数据。"

            desc_text = QLabel(f"<span style='color:#eeeeee;font-size:24px;'>&nbsp;&nbsp;&nbsp;{description_text}</span>")
            desc_text.setTextFormat(Qt.RichText)
            desc_text.setWordWrap(True)
            desc_text.setObjectName("datasetDesc")
            ds_group_layout.addWidget(desc_text)

            ds_layout.addWidget(ds_group)

        # 添加数据服务信息 - 使用白色文字
        service_info = QLabel("""
        <h3 style="color:#ffffff;font-size:30px;">数据服务信息</h3>
        <p style="color:#eeeeee;font-size:24px;">所有数据均通过Copernicus Marine服务获取，访问需要注册账户：</p>
        <ul style="color:#eeeeee;font-size:24px;">
            <li>官方网站：<a href="https://marine.copernicus.eu" style="color:#5dc9e2;text-decoration:underline;">https://marine.copernicus.eu</a></li>
            <li>数据目录：<a href="https://catalogue.marine.copernicus.eu" style="color:#5dc9e2;text-decoration:underline;">https://catalogue.marine.copernicus.eu</a></li>
            <li>API文档：<a href="https://help.marine.copernicus.eu" style="color:#5dc9e2;text-decoration:underline;">https://help.marine.copernicus.eu</a></li>
        </ul>
        <p style="color:#eeeeee;"><b>注意：</b>免费账户有数据下载配额限制，如需大量数据请升级到高级账户</p>
        """)
        service_info.setTextFormat(Qt.RichText)
        service_info.setOpenExternalLinks(True)
        service_info.setObjectName("serviceInfo")
        ds_layout.addWidget(service_info)

        ds_layout.addStretch()
        data_source.setWidget(ds_content)
        help_tabs.addTab(data_source, "数据来源")

        # 3. 关于 - 使用白色文字
        about = QWidget()
        about.setObjectName("aboutContent")
        about.setStyleSheet("background-color: #0d334d;")  # 深蓝色背景
        about_layout = QVBoxLayout(about)
        about_layout.setAlignment(Qt.AlignCenter)
        about_layout.setSpacing(20)
        about_layout.setContentsMargins(20, 20, 20, 20)  # 增加内边距

        # 添加系统图标
        logo = QLabel()
        logo_icon = self.create_app_icon()
        logo_pixmap = logo_icon.pixmap(64, 64)
        logo.setPixmap(logo_pixmap)
        logo.setAlignment(Qt.AlignCenter)
        about_layout.addWidget(logo)

        # 系统信息 - 使用白色文字
        sys_info = QLabel("""
        <h2 style="color:#ffffff;font-size:36px;">海洋数据监测预报系统</h2>
        <p style="color:#eeeeee;font-size:24px;"><b>版本：</b>2.0</p>
        <p style="color:#eeeeee;font-size:24px;"><b>发布日期：</b>2026-06-29</p>
        <p style="color:#eeeeee;font-size:24px;"><b>开发者：</b>YangRui-HEU</p>
        """)
        sys_info.setTextFormat(Qt.RichText)
        sys_info.setAlignment(Qt.AlignCenter)
        sys_info.setObjectName("systemInfo")
        about_layout.addWidget(sys_info)

        # 版权信息 - 使用白色文字
        copyright = QLabel("© 2026 YangRui-HEU. 保留所有权利。")
        copyright.setAlignment(Qt.AlignCenter)
        copyright.setObjectName("copyrightInfo")
        copyright.setStyleSheet("color: #ffffff;")
        about_layout.addWidget(copyright)

        # 技术支持 - 使用白色文字
        support = QLabel("""
        <p style="color:#eeeeee;font-size:24px;"><b>技术支持：</b></p>
        <p style="color:#eeeeee;font-size:24px;">邮箱：<a href="2139625515@qq.com" style="color:#5dc9e2;text-decoration:underline;">2139625515@qq.com</a></p>
        <p style="color:#eeeeee;font-size:24px;">网站：<a href="https://www.oceandata.solutions" style="color:#5dc9e2;text-decoration:underline;">https://www.oceandata.solutions</a></p>
        """)
        support.setTextFormat(Qt.RichText)
        support.setOpenExternalLinks(True)
        support.setAlignment(Qt.AlignCenter)
        support.setObjectName("supportInfo")
        about_layout.addWidget(support)

        help_tabs.addTab(about, "关于")

        layout.addWidget(help_tabs)
        self.tab_widget.addTab(help_tab, "帮助")

    def new_project(self):
        """创建新项目"""
        pass

    def open_project(self):
        """打开项目"""
        pass

    def save_project(self):
        """保存项目"""
        pass

    def show_about(self):
        """显示关于对话框"""
        QMessageBox.information(self, "关于",
                                "海洋数据监测预报系统\n\n"
                                "版本 2.0\n"
                                "© 2026 YangRui-HEU\n\n"
                                "本软件用于获取、管理和可视化海洋数据。")

ocean_style = """
    /* ===== 海洋主题样式表 ===== */

    /* 1. 全局基础设置 */
    QMainWindow {
    /* 基础蓝色渐变 */
    background: qlineargradient(
        spread:pad,
        x1:0.5, y1:0, x2:0.5, y2:1,
        stop:0 #1a6a8f,
        stop:0.5 #0a2a43,
        stop:1 #071f33
    );
    
    /* 波浪条纹效果 */
    background-image: repeating-linear-gradient(
        -5deg,
        transparent,
        transparent 10px,
        rgba(255, 255, 255, 0.1) 10px,
        rgba(255, 255, 255, 0.1) 20px
    );
    }

    /* 2. 文本显示控件 */
    QTextBrowser, QTextEdit, QPlainTextEdit {
        background-color: #0d334d;
        color: #ffffff;
        border: 1px solid #1c5a7c;
        border-radius: 4px;
    }

    /* 3. 按钮样式 */
    QPushButton {
        background-color: transparent;
        border: 1px solid #5dc9e2;
        border-radius: 8px;
        padding: 4px 8px;
        min-height: 24px;
        min-width: 60px;
        font-size: 14px;
        color: #ffffff;
    }

    QPushButton:hover {
        background-color: rgba(93, 201, 226, 0.2);
        border: 1px solid #7adcf5;
    }

    /* 4. 经纬度调节按钮 - 优化深蓝背景样式 */
    QPushButton#latBtn, QPushButton#lonBtn {
        background-color: rgba(255, 255, 255, 0.1); /* 半透明白色背景 */
        border: 1px solid #5dc9e2; /* 浅蓝色边框 */
        border-radius: 6px;
        min-width: 44px;
        min-height: 44px;
        margin: 4px;
        padding: 0;
        font-size: 18px; /* 增大字体 */
        font-weight: bold;
        color: #ffffff; /* 白色文字 */
    }

    /* 上箭头按钮 */
    QPushButton#latBtn {
        qproperty-text: "▲";
    }

    /* 下箭头按钮 */
    QPushButton#lonBtn {
        qproperty-text: "▼";
    }

    /* 悬停效果 */
    QPushButton#latBtn:hover, QPushButton#lonBtn:hover {
        background-color: rgba(93, 201, 226, 0.3); /* 半透明浅蓝 */
        border: 1px solid #ffffff; /* 白色边框 */
    }

    /* 按下效果 */
    QPushButton#latBtn:pressed, QPushButton#lonBtn:pressed {
        background-color: rgba(93, 201, 226, 0.5); /* 更深的半透明蓝 */
        border: 1px solid #ffcc00; /* 黄色边框 */
    }

    /* 5. 标签样式 */
    QLabel {
        color: #ffffff;
        font-size: 14px;
    }
    QLabel[title="true"] {
        font-size: 18px;
        font-weight: bold;
        color: #5dc9e2;
        border-bottom: 2px solid #2d8d9c;
        padding-bottom: 5px;
    }

    /* 6. 选项卡样式 */
    QTabWidget::pane {
        border: 1px solid #1c5a7c;
        background: #0a2a43;
    }
    QTabBar::tab {
        background: #123652;
        color: #a0d0e0;
        padding: 10px 22px;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        border: 1px solid #1c5a7c;
        font-size: 15px;
        font-weight: bold;
        min-height: 24px;
    }
    QTabBar::tab:selected {
        background: #1a6a8f;
        color: #e0f7ff;
        border-bottom-color: #1a6a8f;
    }

    /* 7. 分组框样式 */
    QGroupBox {
        border: 1px solid #2d8d9c;
        border-radius: 8px;
        margin-top: 1.5em;
        padding-top: 12px;
        font-size: 14px;
        color: #ffffff;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top center;
        padding: 0 8px;
        background-color: #0a2a43;
        color: #ffffff;
    }

    /* 8. 输入控件 */
    QLineEdit, QComboBox, QDateEdit, QDoubleSpinBox {
        background-color: #0d334d;
        border: 1px solid #2d8d9c;
        border-radius: 4px;
        padding: 4px;
        selection-background-color: #2d8d9c;
        color: #ffffff;
        min-height: 22px;
    }

    /* 9. 下拉框内容样式 */
    QComboBox QAbstractItemView {
        background-color: #0d334d;
        color: #5dc9e2;
        selection-background-color: #1a6a8f;
        selection-color: #ffffff;
    }

    /* 10. 画布面板样式 */
    #mapCanvas {
        background-color: #0d334d;
        border: 1px solid #1c5a7c;
    }

    /* 11. 元数据面板样式 */
    #metadataView {
        background-color: #0d334d;
        color: #ffffff;
    }

    /* 12. 数据集面板背景 */
    QGroupBox#datasetGroup, QListWidget#loadedDatasetList,
    QTreeWidget#variablesTree {
        background-color: #0d334d;
        color: #ffffff;
    }

    /* 13. 核心变量样式 */
    QTreeWidget#variablesTree::item[core="true"] {
        background-color: #1a6a8f;
        color: #ffffff;
        font-weight: bold;
    }

    /* 14. 可视化空间背景 */
    QWidget#mapCanvas, QWidget#monitorVisual,
    QWidget#processVisual, QWidget#modelVisual {
        background-color: #0d334d;
        border: 1px solid #1c5a7c;
        border-radius: 4px;
    }

    /* 15. 处理设置背景 */
    QGroupBox#processingSettings {
        background-color: #0d334d;
        color: #ffffff;
        border: 1px solid #1c5a7c;
        border-radius: 8px;
    }

    /* 16. 表格样式 */
    QTableWidget {
        background-color: #0d334d;
        border: 1px solid #1c5a7c;
        gridline-color: #1c5a7c;
        color: #e0f0ff;
    }
    QHeaderView::section {
        background-color: #1a6a8f;
        color: #ffffff;
        padding: 4px;
        border: 1px solid #1c5a7c;
    }

    /* 17. 状态栏样式 */
    QStatusBar {
        background-color: #123652;
        color: #a0d0e0;
        border-top: 1px solid #1c5a7c;
    }
    QStatusBar QLabel {
        color: #ffffff;
        font-size: 13px;
    }

    /* 18. 工具按钮样式 */
    QToolButton {
        background-color: transparent;
        border: none;
        padding: 4px;
    }
    QToolButton:hover {
        background-color: #2d8d9c;
        border-radius: 4px;
    }

    /* 19. 特殊符号按钮 */
    QPushButton[symbol="true"] {
        min-width: 24px;
        min-height: 24px;
        font-size: 16px;
        font-weight: bold;
        background-color: #5dc9e2;
        color: #0a2a43;
    }

    /* 20. 进度条样式 */
    QProgressBar {
        border: 1px solid #1c5a7c;
        border-radius: 4px;
        text-align: center;
        height: 16px;
        background: #0d334d;
    }
    QProgressBar::chunk {
        background-color: #2d8d9c;
        width: 10px;
    }

    /* 21. 帮助页特定样式 */
    #helpTab QLabel {
        color: #ffffff;
    }

    /* 22. 关于页特定样式 */
    #aboutContent QLabel {
        color: #ffffff;
        background-color: transparent;
    }
"""


"""
=================================================================
  自定义动画闪屏 — 带波浪动画、轮播图文、进度提示
=================================================================
"""
class AnimatedSplashScreen(QSplashScreen):
    """带动画效果和后台初始化的启动闪屏"""

    # ── 轮播图文 ──
    # 前4项为Emoji图标，后面可以添加自己的图片路径
    # 如果图片文件存在，会自动加载并显示
    CAROUSEL = [
        ("🌊", "海洋数据监测预报系统", "基于Copernicus Marine数据服务"),
        ("🗺️", "多源数据融合", "卫星遥感 · 现场观测 · 数值模型"),
        ("🤖", "AI智能预测", "深度学习 · 时空协同 · 7天预报"),
        ("📊", "多维可视化", "空间分布 · 时间序列 · 实时监测"),
        # 以下是图片轮播示例（把图片放到代码同级目录即可）：
        # ("001.png", "图片1", "描述1"),
        # ("002.png", "图片2", "描述2"),
        # ("003.png", "图片3", "描述3"),
        # ("004.png", "图片4", "描述4"),
        # ("005.png", "图片5", "描述5"),
    ]

    def __init__(self):
        self.size = QSize(1200, 790)  # 再放大20%，元素完整铺开
        pix = QPixmap(self.size)
        pix.fill(Qt.transparent)
        super().__init__(pix)
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, False)

        # 准备轮播项（加载外部图片）
        self._slides = []
        script_dir = os.path.dirname(__file__)
        for item in self.CAROUSEL:
            icon_text, title_text, desc_text = item
            # 检查是否是图片文件路径
            img_path = os.path.join(script_dir, icon_text)
            if os.path.isfile(img_path) and icon_text.lower().endswith(('.png', '.jpg', '.jpeg')):
                pixmap = QPixmap(img_path)
                if not pixmap.isNull():
                    # 缩放图片到合适尺寸
                    pixmap = pixmap.scaled(300, 200, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    self._slides.append(("image", pixmap, title_text, desc_text))
                    continue
            self._slides.append(("emoji", icon_text, title_text, desc_text))

        # 动画控制
        self._wave_offset = 0.0
        self._carousel_idx = 0
        self._progress = 0
        self._message = "正在初始化..."
        self._dots = 0

        # 定时器：波浪动画
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._tick)
        self._anim_timer.start(50)

        # 定时器：轮播切换
        self._carousel_timer = QTimer(self)
        self._carousel_timer.timeout.connect(self._next_carousel)
        self._carousel_timer.start(3500)  # 3.5秒切换

        self.show()

    def set_progress(self, value: int, message: str = ""):
        """更新进度（0-100）和提示文字"""
        self._progress = min(max(value, 0), 100)
        if message:
            self._message = message
        QApplication.processEvents()

    def _tick(self):
        """动画帧更新"""
        self._wave_offset = (self._wave_offset + 0.08) % (2 * 3.14159)
        self._dots = (self._dots + 1) % 20
        self.repaint()

    def _next_carousel(self):
        self._carousel_idx = (self._carousel_idx + 1) % len(self._slides)

    def paintEvent(self, event):
        painter = QPainter(self)
        if not painter.isActive():
            return
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.size.width(), self.size.height()

        # ── 背景渐变 ──
        grad = QLinearGradient(0, 0, 0, h)
        grad.setColorAt(0.0, QColor(6, 22, 48))
        grad.setColorAt(0.5, QColor(10, 38, 68))
        grad.setColorAt(1.0, QColor(4, 16, 38))
        painter.fillRect(self.rect(), grad)

        # ── 波浪效果（铺满底部） ──
        for layer, (amp, freq, color, alpha) in enumerate([
            (25, 0.012, QColor(30, 144, 200), 40),
            (35, 0.016, QColor(50, 180, 230), 30),
            (18, 0.010, QColor(100, 210, 255), 20),
        ]):
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), alpha), 2))
            path = QPainterPath()
            base_y = h - 120 + layer * 30
            path.moveTo(0, base_y)
            for x in range(0, w + 2, 4):
                y = base_y + amp * math.sin(x * freq + self._wave_offset + layer * 1.5)
                path.lineTo(x, y)
            path.lineTo(w, h)
            path.lineTo(0, h)
            path.closeSubpath()
            painter.fillPath(path, QColor(color.red(), color.green(), color.blue(), alpha // 2))

        # ── 顶部装饰线 ──
        grad2 = QLinearGradient(0, 0, w, 0)
        grad2.setColorAt(0.0, QColor(30, 144, 200, 0))
        grad2.setColorAt(0.5, QColor(30, 144, 200, 120))
        grad2.setColorAt(1.0, QColor(30, 144, 200, 0))
        painter.fillRect(0, 0, w, 4, grad2)

        # ── 底部装饰线 ──
        painter.fillRect(0, h - 80, w, 1, QColor(30, 144, 200, 80))

        # ── 标题（顶部区域） ──
        title_font = QFont("Microsoft YaHei UI", 32, QFont.Bold)
        painter.setFont(title_font)
        painter.setPen(QColor(220, 240, 255))
        painter.drawText(QRect(0, 60, w, 60), Qt.AlignCenter, "海洋数据监测预报系统")

        # ── 副标题 ──
        sub_font = QFont("Microsoft YaHei UI", 15)
        painter.setFont(sub_font)
        painter.setPen(QColor(150, 200, 230))
        painter.drawText(QRect(0, 125, w, 30), Qt.AlignCenter,
                         "Multi-variable Spatiotemporal Ocean Intelligence System")

        # ── 轮播内容（中部区域） ──
        slide_type, *slide_data = self._slides[self._carousel_idx]

        if slide_type == "image":
            img_pixmap = slide_data[0]
            display_w = min(img_pixmap.width(), 450)
            display_h = int(display_w * img_pixmap.height() / img_pixmap.width())
            scaled = img_pixmap.scaled(display_w, display_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            img_x = (w - scaled.width()) // 2
            img_y = 200
            painter.drawPixmap(img_x, img_y, scaled)
            if slide_data[1]:
                painter.setPen(QColor(200, 230, 255))
                card_font = QFont("Microsoft YaHei UI", 22, QFont.Bold)
                painter.setFont(card_font)
                painter.drawText(QRect(80, img_y + scaled.height() + 15, w - 160, 40), Qt.AlignCenter, slide_data[1])
            if slide_data[2]:
                painter.setPen(QColor(160, 200, 230))
                desc_font = QFont("Microsoft YaHei UI", 16)
                painter.setFont(desc_font)
                painter.drawText(QRect(80, img_y + scaled.height() + 55, w - 160, 32), Qt.AlignCenter, slide_data[2])
        else:
            icon_text, title_text, desc_text = slide_data
            icon_font = QFont("Segoe UI Emoji", 60)
            painter.setFont(icon_font)
            painter.setPen(QColor(100, 210, 255))
            painter.drawText(QRect(0, 195, w, 90), Qt.AlignCenter, icon_text)

            painter.setPen(QColor(200, 230, 255))
            card_font = QFont("Microsoft YaHei UI", 22, QFont.Bold)
            painter.setFont(card_font)
            painter.drawText(QRect(80, 300, w - 160, 45), Qt.AlignCenter, title_text)

            painter.setPen(QColor(160, 200, 230))
            desc_font = QFont("Microsoft YaHei UI", 16)
            painter.setFont(desc_font)
            painter.drawText(QRect(80, 350, w - 160, 32), Qt.AlignCenter, desc_text)

        # ── 进度条（偏下区域） ──
        bar_x, bar_y, bar_w, bar_h = 150, 500, w - 300, 12
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(30, 80, 130, 100))
        painter.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 6, 6)
        grad3 = QLinearGradient(bar_x, 0, bar_x + bar_w, 0)
        grad3.setColorAt(0.0, QColor(30, 144, 200))
        grad3.setColorAt(0.5, QColor(80, 200, 240))
        grad3.setColorAt(1.0, QColor(30, 144, 200))
        painter.setBrush(grad3)
        fill_w = int(bar_w * self._progress / 100)
        if fill_w > 0:
            painter.drawRoundedRect(bar_x, bar_y, fill_w, bar_h, 6, 6)

        # ── 进度文字 & 消息 ──
        msg_font = QFont("Microsoft YaHei UI", 14)
        painter.setFont(msg_font)
        painter.setPen(QColor(180, 210, 235))
        dots_str = "." * (self._dots // 5 % 4)
        painter.drawText(QRect(0, 535, w, 32), Qt.AlignCenter,
                         f"{self._message}{dots_str}")

        painter.setPen(QColor(100, 160, 200))
        pct_font = QFont("Microsoft YaHei UI", 14)
        painter.setFont(pct_font)
        painter.drawText(QRect(0, 568, w, 26), Qt.AlignCenter,
                         f"{self._progress}%")

        # ── 底部版本信息 ──
        ver_font = QFont("Microsoft YaHei UI", 12)
        painter.setFont(ver_font)
        painter.setPen(QColor(80, 130, 170))
        painter.drawText(QRect(30, h - 55, w - 60, 28), Qt.AlignLeft,
                         "YangRui-HEU © 2026")
        painter.drawText(QRect(30, h - 55, w - 60, 28), Qt.AlignRight,
                         "v2.0")

        painter.end()


# ──────────────────────────────────────────────
#  应用入口
# ──────────────────────────────────────────────
# 统一主题（见 ui_theme.py）——覆盖 2.0 内置的 ocean_style。
# 2.0 内置样式里使用了 Qt 不支持的 repeating-linear-gradient，
# 会导致整份 QSS 被静默丢弃（界面没有配色）。
try:
    from ui_theme import OCEAN_QSS as ocean_style
except Exception as _theme_err:  # noqa: BLE001
    print(f"提示: 未能加载统一主题({_theme_err})，回退 2.0 内置样式")

if __name__ == "__main__":
    app = QApplication(sys.argv)

    # 创建动画闪屏
    splash = AnimatedSplashScreen()
    splash.set_progress(3, "正在初始化...")
    app.processEvents()

    app.setFont(QFont("Microsoft YaHei UI", 12))
    app.setStyleSheet(ocean_style)

    splash.set_progress(8, "正在创建主窗口...")
    app.processEvents()

    main_window = MarineApp()

    splash.set_progress(15, "正在扫描数据区域...")
    app.processEvents()

    # ── 执行扫描（scan内部已添加processEvents，不会卡界面） ──
    if hasattr(main_window, 'model_prediction_tab'):
        mp = main_window.model_prediction_tab
        try:
            mp.scan_available_dates_and_regions()
            regions = len(mp.valid_regions)
            files = len(mp.available_dates)
            splash.set_progress(55, f"扫描完成: {regions}个区域, {files}个文件")
        except Exception as e:
            splash.set_progress(55, f"扫描跳过: {e}")
        app.processEvents()

    splash.set_progress(65, "准备界面控件...")
    app.processEvents()

    splash.set_progress(80, "准备界面...")
    app.processEvents()

    # 设置关键控件的对象名
    if hasattr(main_window, 'map_canvas'):
        main_window.map_canvas.setObjectName("mapCanvas")
    if hasattr(main_window, 'metadata_view'):
        main_window.metadata_view.setObjectName("metadataView")
    if hasattr(main_window, 'lat_up_btn'):
        main_window.lat_up_btn.setObjectName("latBtn")
    if hasattr(main_window, 'lat_down_btn'):
        main_window.lat_down_btn.setObjectName("latBtn")
    if hasattr(main_window, 'lon_up_btn'):
        main_window.lon_up_btn.setObjectName("lonBtn")
    if hasattr(main_window, 'lon_down_btn'):
        main_window.lon_down_btn.setObjectName("lonBtn")

    comboboxes = main_window.findChildren(QComboBox)
    for cb in comboboxes:
        if cb.view():
            cb.view().setStyleSheet("""
                QListView {
                    background-color: #0d334d;
                    color: #5dc9e2;
                }
                QListView::item:selected {
                    background-color: #1a6a8f;
                    color: #ffffff;
                }
            """)

    # ── 记住窗口大小/位置与上次停留的标签页 ──
    try:
        from PyQt5.QtCore import QSettings

        _settings = QSettings("HEU-Ocean", "BOHAI-Forecast")
        _geo = _settings.value("window/geometry")
        if _geo is not None:
            main_window.restoreGeometry(_geo)
        _tab = _settings.value("window/tab", 0, type=int)
        if 0 <= _tab < main_window.tab_widget.count():
            main_window.tab_widget.setCurrentIndex(_tab)

        def _save_state():
            _settings.setValue("window/geometry", main_window.saveGeometry())
            _settings.setValue("window/tab", main_window.tab_widget.currentIndex())

        app.aboutToQuit.connect(_save_state)
    except Exception as _e:  # noqa: BLE001
        print(f"提示: 窗口状态记忆未启用({_e})")

    splash.set_progress(100, "准备就绪！")
    app.processEvents()
    time.sleep(0.3)

    splash.finish(main_window)
    main_window.show()
    sys.exit(app.exec_())


# ocean_style = """
#     /* ===== 修复问题后的样式表 ===== */
#
#     /* 1. 修复帮助文档文字显示问题 */
#     QTextBrowser, QTextEdit, QPlainTextEdit {
#         background-color: #ffffff;  /* 白色背景确保可读性 */
#         color: #000000;  /* 黑色文字提高可读性 */
#         border: 1px solid #1c5a7c;
#         border-radius: 4px;
#     }
#
#     /* 2. 优化全局字体设置 (不再强制所有文本为浅色) */
#     QMainWindow {
#         background-color: #0a2a43;
#     }
#
#     /* ===== 按钮大小优化 ===== */
#     QPushButton {
#         background-color: #1a6a8f;
#         border: 1px solid #2d8d9c;
#         border-radius: 8px;
#         padding: 4px 8px;  /* 减小内边距 */
#         min-height: 24px;  /* 减小最小高度 */
#         min-width: 60px;   /* 设置最小宽度 */
#         font-size: 12px;   /* 适当减小字体 */
#         color: #ffffff;    /* 白色文字确保可读 */
#     }
#
#     /* ===== 经纬度调整按钮专门样式 ===== */
#     QPushButton#latBtn, QPushButton#lonBtn {
#         background-color: #5dc9e2;  /* 更明亮的蓝色 */
#         border: 1px solid #2d8d9c;
#         color: #0a2a43;   /* 深蓝色文字形成对比 */
#         min-width: 30px;   /* 更小的宽度 */
#         font-weight: bold; /* 加粗字体 */
#     }
#
#     QPushButton#latBtn:hover, QPushButton#lonBtn:hover {
#         background-color: #7adcf5; /* 悬停时更亮 */
#         border: 2px solid #ffffff; /* 添加白色边框 */
#     }
#
#     /* ===== 主要组件样式 ===== */
#     QLabel {
#         color: #e0f0ff;
#         font-size: 12px;
#     }
#
#     QLabel[title="true"] {
#         font-size: 16px;
#         font-weight: bold;
#         color: #5dc9e2;
#         border-bottom: 2px solid #2d8d9c;
#         padding-bottom: 5px;
#     }
#
#     QTabWidget::pane {
#         border: 1px solid #1c5a7c;
#         background: #0a2a43;
#     }
#
#     QTabBar::tab {
#         background: #123652;
#         color: #a0d0e0;
#         padding: 8px 15px;
#         border-top-left-radius: 5px;
#         border-top-right-radius: 5px;
#         border: 1px solid #1c5a7c;
#         font-size: 12px;
#     }
#
#     QTabBar::tab:selected {
#         background: #1a6a8f;
#         color: #e0f7ff;
#         border-bottom-color: #1a6a8f;
#     }
#
#     QGroupBox {
#         border: 1px solid #2d8d9c;
#         border-radius: 8px;
#         margin-top: 1.5em;
#         padding-top: 10px;
#         font-size: 12px;
#     }
#
#     QGroupBox::title {
#         subcontrol-origin: margin;
#         subcontrol-position: top center;
#         padding: 0 8px;
#         background-color: #0a2a43;
#         color: #5dc9e2;
#     }
#
#     /* ===== 输入控件 ===== */
#     QLineEdit, QComboBox, QDateEdit, QDoubleSpinBox {
#         background-color: #0d334d;
#         border: 1px solid #2d8d9c;
#         border-radius: 4px;
#         padding: 4px;  /* 减小内边距 */
#         selection-background-color: #2d8d9c;
#         color: #ffffff;  /* 确保文字可读 */
#         min-height: 22px; /* 减小高度 */
#     }
#
#     /* ===== 表格和图表 ===== */
#     QTableWidget {
#         background-color: #0d334d;
#         border: 1px solid #1c5a7c;
#         gridline-color: #1c5a7c;
#         color: #e0f0ff;
#     }
#
#     QHeaderView::section {
#         background-color: #1a6a8f;
#         color: #ffffff;
#         padding: 4px;
#         border: 1px solid #1c5a7c;
#     }
#
#     /* ===== 状态栏优化 ===== */
#     QStatusBar {
#         background-color: #123652;
#         color: #a0d0e0;
#         border-top: 1px solid #1c5a7c;
#     }
#
#     QStatusBar QLabel {
#         color: #ffffff;
#         font-size: 11px;
#     }
#
#     /* ===== 修复图标显示问题 ===== */
#     QToolButton {
#         background-color: transparent;
#         border: none;
#         padding: 4px;
#     }
#
#     QToolButton:hover {
#         background-color: #2d8d9c;
#         border-radius: 4px;
#     }
#
#     /* ===== 特殊符号按钮 (如+-) ===== */
#     QPushButton[symbol="true"] {
#         min-width: 24px;
#         min-height: 24px;
#         font-size: 16px;
#         font-weight: bold;
#         background-color: #5dc9e2;
#         color: #0a2a43;
#     }
#
#     /* ===== 进度条优化 ===== */
#     QProgressBar {
#         border: 1px solid #1c5a7c;
#         border-radius: 4px;
#         text-align: center;
#         height: 16px;  /* 减小高度 */
#     }
#
#     QProgressBar::chunk {
#         background-color: #2d8d9c;
#         width: 10px;
#     }
# """
#
#
# # 应用样式表的代码建议
# if __name__ == "__main__":
#     app = QApplication(sys.argv)
#
#     # 设置全局字体
#     font = QFont("Arial", 9)
#     app.setFont(font)
#
#     # 应用样式表
#     app.setStyleSheet(ocean_style)
#
#     # 创建并显示主窗口
#     main_window = MarineApp()
#
#     # 为需要特殊样式的控件设置属性
#     # 示例: 设置标题标签的title属性为true
#     title_label = main_window.findChild(QLabel, "titleLabel")
#     if title_label:
#         title_label.setProperty("title", "true")
#
#     # 示例: 为经纬度按钮添加标识
#     lat_btn = main_window.findChild(QPushButton, "latitudeButton")
#     if lat_btn:
#         lat_btn.setObjectName("latBtn")
#
#     main_window.show()
#     sys.exit(app.exec_())

# # 主程序入口
# if __name__ == "__main__":
#     app = QApplication(sys.argv)
#
#     # 设置应用样式
#     app.setStyle("Fusion")
#
#
#     # 创建并显示主窗口
#     main_window = MarineApp()
#     main_window.show()
#     main_window.raise_()  # 确保窗口在最前面
#
#     sys.exit(app.exec_())