import os.path
import matplotlib
import re
import pandas as pd
from PyQt5 import uic
from PyQt5.QtCore import Qt, QFile, QSize
from PyQt5.Qt import QApplication, QWidget, QThread, pyqtSignal, QTableWidgetItem, QHeaderView
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QFileDialog
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.ticker import FormatStrFormatter
from User_Data_Process import *
from Tools import *
from Predict import *
from datetime import datetime
import xlsxwriter

matplotlib.use('Agg')


# ---------------------------------------------------------------------------
# 路径与设备工具
# ---------------------------------------------------------------------------
# 原实现把数据目录写死成 'RecordData/LandMaskData' 等，但实际文件位于工程根目录
# 的 LandMaskData/、SSDAverageData/，导致 initModels() 必然 FileNotFoundError。
# 这里按候选顺序解析，兼容两种布局。
_DATA_DIR_CANDIDATES = {
    'land_mask': ('RecordData/LandMaskData', 'LandMaskData'),
    'ssd_average': ('RecordData/SSDAverageData', 'SSDAverageData'),
    'trained_model': ('TrainedModel', 'RecordData/TrainedModel'),
    'preandloss': ('PreandLoss', 'RecordData/PreandLoss'),
    'region_png': ('RecordData/RegionDivision.png', 'RegionDivision.png'),
    'fit_record': ('FitRecord.txt', 'RecordData/FitRecord.txt'),
}


def resolve_data_path(key):
    """按候选列表返回第一个存在的路径；都不存在时返回首选路径（便于报错定位）。"""
    candidates = _DATA_DIR_CANDIDATES.get(key, (key,))
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


def get_device():
    """优先 CUDA，无 GPU 时退回 CPU（原实现硬编码 .cuda()，无卡机器直接崩）。"""
    import torch as _torch

    return _torch.device('cuda' if _torch.cuda.is_available() else 'cpu')


class NcDataProcess(QThread):
    User_dataProcess_signal = pyqtSignal(str, str, str, dict)

    def __init__(self, NcDataProcess_receive_signal, DataBarProgress_signal):
        super().__init__()
        self.NcDataProcess_receive_signal = NcDataProcess_receive_signal
        self.BarProgress_signal = DataBarProgress_signal
        self.PT = TaskProgress()

    def Process_run(self, inFeature_signal, inNc_signal, inSignName_signal, UserDict):
        UserDict[f'{inFeature_signal}_{inSignName_signal}'] = inFeature_signal + inSignName_signal  # 给用户字典添加字段
        # NcData_Process(input_feature_name=inFeature_signal, input_nc=inNc_signal, input_SignName=inSignName)  # 处理对应数据
        # stopEvent = threading.Event()
        TaskThread = threading.Thread(target=NcData_Process,
                                      args=(inFeature_signal, inNc_signal, inSignName_signal,
                                            self.PT, self.BarProgress_signal, self.NcDataProcess_receive_signal,
                                            UserDict))

        TaskThread.start()


class DeleteSign(QThread):  # 删除标记文件线程
    DeleteSign_signal = pyqtSignal(str, str, dict)

    def __init__(self, DeleteSign_receive_signal, DeleteBarProgress_signal):
        super().__init__()
        self.DeleteSign_receive_signal = DeleteSign_receive_signal
        self.DeleteBarProgress_signal = DeleteBarProgress_signal

        self.ProgressTracker = TaskProgress()

    # 将实际删除过程放在线程里
    def Delete_run_thread(self, DeletedFeature, DeletedSign, UserDict):
        deletedfeature = DeletedFeature.lower()  # 先转小写
        deleted_name_list = []
        if deletedfeature == 'ssd':
            self.ProgressTracker.update_progress(30, self.DeleteBarProgress_signal)
            delete_text_folder1 = delete_directory(directory=os.path.join('UserData',
                                                                          deletedfeature + '_BOHAI_turned_80_det_sliced_8'
                                                                          + '_VMDmode1' + '_' + DeletedSign))
            self.ProgressTracker.update_progress(60, self.DeleteBarProgress_signal)
            delete_text_folder2 = delete_directory(directory=os.path.join('UserData',
                                                                          deletedfeature + '_BOHAI_turned_80_det_sliced_8'
                                                                          + '_VMDmode2' + '_' + DeletedSign))
            self.ProgressTracker.update_progress(90, self.DeleteBarProgress_signal)
            delete_text_folder3 = delete_directory(directory=os.path.join('UserData',
                                                                          deletedfeature + '_BOHAI_turned_80_det_sliced_8'
                                                                          + '_VMDmode3' + '_' + DeletedSign))
            deleted_name_list.append(delete_text_folder1)
            deleted_name_list.append(delete_text_folder2)
            deleted_name_list.append(delete_text_folder3)
        else:
            self.ProgressTracker.update_progress(50, self.DeleteBarProgress_signal)
            delete_text_folder = delete_directory(directory=os.path.join('UserData',
                                                                         deletedfeature + '_BOHAI_turned_80_det_sliced_8'
                                                                         + '_' + DeletedSign))
            deleted_name_list.append(delete_text_folder)
            deleted_name_list.append('')
            deleted_name_list.append('')
        self.ProgressTracker.update_progress(95, self.DeleteBarProgress_signal)
        delete_text_npy = delete_npy_file(file_path=os.path.join('UserData',
                                                                 deletedfeature + '_avg_array_80'
                                                                 + '_' + DeletedSign + '.npy'))
        del UserDict[DeletedFeature + '_' + DeletedSign]  # 删除字典对应用户标签
        self.ProgressTracker.update_progress(100, self.DeleteBarProgress_signal)
        self.DeleteSign_receive_signal.emit(deleted_name_list, delete_text_npy, UserDict)

    def Delete_run(self, DeletedFeature, DeletedSign, UserDict):
        self.ProgressTracker.update_progress(0, self.DeleteBarProgress_signal)
        delete_thread = threading.Thread(target=self.Delete_run_thread, args=(DeletedFeature, DeletedSign, UserDict))
        delete_thread.start()


class Network(QThread):  # 网络运行线程
    PredictSign_signal = pyqtSignal(str, dict, str)

    def __init__(self, YPreDictOutTSignal, PredictBarProgress_signal):
        super().__init__()
        self.YPreDictOutTSignal = YPreDictOutTSignal
        self.PredictBarProgress_signal = PredictBarProgress_signal
        self.Evaluation = Evaluation()
        self.Evaluation_picture = Evaluation_Picture()
        self.OceanNum = read_OceanNumTxt_files(file_path='OceanNum.txt')

        self.ProgressTracker = TaskProgress()

    # 将模型预测部分单独拿出放在线程里防止页面卡死
    def model_run(self, ProcessText, add_value, ModelsDict, DayList, MAE_dict, MRE_dict, PRE_dict, y_pre_dict,
                  PredictSign):
        for RegionModel, RegionModelValue in ModelsDict.items():
            ProcessText += add_value
            self.ProgressTracker.update_progress(ProcessText, self.PredictBarProgress_signal)
            _, row, col = RegionModel.split('_')
            print(f'Network running for Target Region:{row}_{col},please waiting...')
            landnum = 64 - self.OceanNum[f'{row}_{col}']
            MAEfloderOrigin = os.path.join(resolve_data_path('preandloss'), f'loss_MAE_{row}_{col}')
            RMSEfloderOrigin = os.path.join(resolve_data_path('preandloss'), f'loss_RMSE_{row}_{col}')
            MREfloderOrigin = os.path.join(resolve_data_path('preandloss'), f'loss_MRE_{row}_{col}')
            PREfloderOrigin = os.path.join(resolve_data_path('preandloss'), f'pre_val_avg_{row}_{col}')
            MAE = []
            MRE = []
            PRE = []
            MAEfloder = os.listdir(MAEfloderOrigin)
            MAEfloderSorted = sorted(MAEfloder,
                                     key=lambda x: (int(x.split('_')[0]), int(x.split('_')[1].split('.')[0])))
            MREfloder = os.listdir(MREfloderOrigin)
            MREfloderSorted = sorted(MREfloder,
                                     key=lambda x: (int(x.split('_')[0]), int(x.split('_')[1].split('.')[0])))
            PREfloder = os.listdir(PREfloderOrigin)
            PREfloderSorted = sorted(PREfloder, key=lambda x: int(x.split('.')[0]))
            # print(PREfloderSorted)

            for file_name in MAEfloderSorted:
                if file_name.endswith('.npy'):
                    for i in DayList:
                        if int(file_name.split('.')[-2].split('_')[-2]) == i:
                            MAE.append(np.load(os.path.join(MAEfloderOrigin, file_name)))  # 7个8*8
            for file_name in MREfloderSorted:
                if file_name.endswith('.npy'):
                    for i in DayList:
                        if int(file_name.split('.')[-2].split('_')[-2]) == i:
                            MRE.append(np.load(os.path.join(MREfloderOrigin, file_name)))  # 7个8*8
            for file_name in PREfloderSorted:
                if file_name.endswith('.npy'):
                    if int(file_name.split('.')[-2]) == DayList[0]:
                        print(os.path.join(PREfloderOrigin, file_name))
                        PRE.append(np.load(os.path.join(PREfloderOrigin, file_name)))  # 7*8*8

            MAE_dict[f'{row}_{col}'] = np.array(MAE).squeeze()
            MRE_dict[f'{row}_{col}'] = np.array(MRE).squeeze()
            PRE_dict[f'{row}_{col}'] = np.array(PRE).squeeze()
            # print(PRE_dict[f'{0}_{8}'])
            # print(PRE_dict[f'{0}_{8}'].shape)

            VMDmode1 = []
            VMDmode2 = []
            VMDmode3 = []
            SST = []
            SSS = []
            VMDmode1folder = os.path.join('UserData', 'ssd_BOHAI_turned_80_det_sliced_8_VMDmode1')
            VMDmode2folder = os.path.join('UserData', 'ssd_BOHAI_turned_80_det_sliced_8_VMDmode2')
            VMDmode3folder = os.path.join('UserData', 'ssd_BOHAI_turned_80_det_sliced_8_VMDmode3')
            SSTfolder = os.path.join('UserData', 'sst_BOHAI_turned_80_det_sliced_8')
            SSSfolder = os.path.join('UserData', 'sss_BOHAI_turned_80_det_sliced_8')
            for file_name in os.listdir(os.path.join(VMDmode1folder + '_' + PredictSign, f'{row}_{col}')):
                if file_name.endswith('.npy'):
                    VMDmode1.append(np.expand_dims(
                        np.load(os.path.join(VMDmode1folder + '_' + PredictSign, f'{row}_{col}', file_name)), axis=0))
            for file_name in os.listdir(os.path.join(VMDmode2folder + '_' + PredictSign, f'{row}_{col}')):
                if file_name.endswith('.npy'):
                    VMDmode2.append(np.expand_dims(
                        np.load(os.path.join(VMDmode2folder + '_' + PredictSign, f'{row}_{col}', file_name)), axis=0))
            for file_name in os.listdir(os.path.join(VMDmode3folder + '_' + PredictSign, f'{row}_{col}')):
                if file_name.endswith('.npy'):
                    VMDmode3.append(np.expand_dims(
                        np.load(os.path.join(VMDmode3folder + '_' + PredictSign, f'{row}_{col}', file_name)), axis=0))
            for file_name in os.listdir(os.path.join(SSTfolder + '_' + PredictSign, f'{row}_{col}')):
                if file_name.endswith('.npy'):
                    SST.append(
                        np.expand_dims(np.load(os.path.join(SSTfolder + '_' + PredictSign, f'{row}_{col}', file_name)),
                                       axis=0))
            for file_name in os.listdir(os.path.join(SSSfolder + '_' + PredictSign, f'{row}_{col}')):
                if file_name.endswith('.npy'):
                    SSS.append(
                        np.expand_dims(np.load(os.path.join(SSSfolder + '_' + PredictSign, f'{row}_{col}', file_name)),
                                       axis=0))
            VMDmode1 = torch.FloatTensor(np.concatenate(VMDmode1)).unsqueeze(dim=0).to(get_device())
            VMDmode2 = torch.FloatTensor(np.concatenate(VMDmode2)).unsqueeze(dim=0).to(get_device())
            VMDmode3 = torch.FloatTensor(np.concatenate(VMDmode3)).unsqueeze(dim=0).to(get_device())
            SST = torch.FloatTensor(np.concatenate(SST)).unsqueeze(dim=0).to(get_device())
            SSS = torch.FloatTensor(np.concatenate(SSS)).unsqueeze(dim=0).to(get_device())
            # print(SSS.shape)
            SSDtest = VMDmode1[:, :7, :, :] + VMDmode2[:, :7, :, :] + VMDmode3[:, :7, :, :]  # TODO:测试用，待删除
            y_pre = RegionModelValue(VMDmode1, VMDmode2, VMDmode3, SST, SSS)

            # 这些注释配合下面的绘图显示使用
            # MAE, RMSE, MRE, PACC = self.Evaluation(y_pre, SSDtest, landnum)
            MAE_picture, RMSE_picture, MRE_picture = self.Evaluation_picture(y_pre, SSDtest)
            y_pre, MAE_picture, RMSE_picture, MRE_picture = y_pre.squeeze(), MAE_picture.squeeze(), RMSE_picture.squeeze(), MRE_picture.squeeze()
            y_pre = y_pre.squeeze()
            y_pre_np = y_pre.cpu().detach().numpy()

            y_pre_dict[f'{row}_{col}'] = y_pre_np
            #
            # # 这部分是预测值、mre、mae、rmse的绘图展示，用来看显示效果，目前看没问题，要用的话直接取消注释就行
            # # fig, axs = plt.subplots(7, 4, figsize=(14, 14))  # 4改为实际能预测的区域数目
            # # for i in range(7):
            # #     im1 = axs[i, 0].imshow(y_pre_np[i], cmap='jet', norm=LogNorm())
            # #     axs[i, 0].set_title(f'y_pre Tensor {i + 1}')
            # #     axs[i, 0].axis('off')
            # #     fig.colorbar(im1, ax=axs[i, 0])
            # #     im2 = axs[i, 1].imshow(MAE_picture_np[i], cmap='jet', norm=LogNorm())
            # #     axs[i, 1].set_title(f'MAE_picture Tensor {i + 1}')
            # #     axs[i, 1].axis('off')
            # #     fig.colorbar(im2, ax=axs[i, 1])
            # #     im3 = axs[i, 2].imshow(RMSE_picture_np[i], cmap='jet', norm=LogNorm())
            # #     axs[i, 2].set_title(f'RMSE_picture Tensor {i + 1}')
            # #     axs[i, 2].axis('off')
            # #     fig.colorbar(im3, ax=axs[i, 2])
            # #     im4 = axs[i, 3].imshow(MRE_picture_np[i], cmap='jet', norm=LogNorm())
            # #     axs[i, 3].set_title(f'MRE_picture Tensor {i + 1}')
            # #     axs[i, 3].axis('off')
            # #     fig.colorbar(im4, ax=axs[i, 3])
            # # plt.tight_layout()
            # # plt.show()
            # PRE_dict[f'{row}_{col}'] = y_pre_np
        # ProcessText = 100
        # self.ProgressTracker.update_progress(ProcessText, self.PredictBarProgress_signal)
        self.YPreDictOutTSignal.emit(PRE_dict, MAE_dict, MRE_dict, y_pre_dict)

    def network_run(self, PredictSign, ModelsDict, PreStartDay):
        print(f'Network running for Target {PredictSign},please waiting...')

        # print(ModelsDict)
        PRE_dict = {}
        MAE_dict = {}
        MRE_dict = {}

        y_pre_dict = {}

        ProcessText = 0
        self.ProgressTracker.update_progress(ProcessText, self.PredictBarProgress_signal)
        # 2019.2.26 to 105
        year, month, day = map(int, PreStartDay.split('-'))  # 分割字符串并将对应的年月日转换为int类型
        StartDay = abs((datetime(year, month, day) - datetime(2019, 4, 4)).days)  # 计算距离2019.4.4的天数
        DayList = [i for i in range(StartDay, StartDay + 7)]
        model_len = len(ModelsDict)
        add_value = 93 / model_len
        ModelThread = threading.Thread(target=self.model_run,
                                       args=(ProcessText, add_value, ModelsDict,
                                             DayList, MAE_dict, MRE_dict, PRE_dict,
                                             y_pre_dict, PredictSign))
        ModelThread.start()


class UI(QWidget):  # 主线程
    NcDataProcess_receive_signal = pyqtSignal(str, dict)
    network_receive_signal = pyqtSignal(dict, dict, dict, dict)
    DeleteSign_receive_signal = pyqtSignal(list, str, dict)
    DataBarProgress_signal = pyqtSignal(int)  # 对应于数据预处理的进度条信号
    PredictBarProgress_signal = pyqtSignal(int)  # 对应于开始预测的进度条信号
    DeleteBarProgress_signal = pyqtSignal(int)  # 对应于删除标记的进度条信号

    def __init__(self):
        super().__init__()
        self.DeleteSign_thread = None
        self.Network_thread = None
        self.NcDataProcess_thread = None
        self.init_ui()
        self.initThread()
        self.initFrames()
        self.initButtonConnect()
        self.UserDict = {}  # 用户数据名存储字典
        self.initModels()

    def init_ui(self):
        self.ui = uic.loadUi('BOHAI.ui')

    def initThread(self):
        self.NcDataProcess_thread = NcDataProcess(self.NcDataProcess_receive_signal, self.DataBarProgress_signal)
        self.NcDataProcess_thread.User_dataProcess_signal.connect(self.NcDataProcess_thread.Process_run)
        self.NcDataProcess_thread.start()
        self.NcDataProcess_receive_signal.connect(self.NcDataProcess_show)
        self.DataBarProgress_signal.connect(self.ProgressShow)  # 进度条显示

        self.Network_thread = Network(self.network_receive_signal, self.PredictBarProgress_signal)
        self.Network_thread.PredictSign_signal.connect(self.Network_thread.network_run)
        self.Network_thread.start()
        self.network_receive_signal.connect(self.network_show)
        self.network_receive_signal.connect(self.PredictSave)
        self.PredictBarProgress_signal.connect(self.ProgressShow)  # 进度条显示

        self.DeleteSign_thread = DeleteSign(self.DeleteSign_receive_signal, self.DeleteBarProgress_signal)
        self.DeleteSign_thread.DeleteSign_signal.connect(self.DeleteSign_thread.Delete_run)
        self.DeleteSign_thread.start()
        self.DeleteSign_receive_signal.connect(self.DeleteSign_show)
        self.DeleteBarProgress_signal.connect(self.ProgressShow)  # 进度条显示

    def initButtonConnect(self):
        self.NetRun_button.clicked.connect(self.network_run)
        self.DataProcess_button.clicked.connect(self.NcDataProcess_run)
        self.DeleteSign_button.clicked.connect(self.DeleteSign_run)
        self.TestRecord_button.clicked.connect(self.DataDisWidgetUpdate)
        self.ReadFile_button.clicked.connect(self.readFile)
        # self.NcDataProcess_thread.ProgressBar_signal.connect(self.ProgressBar.setValue)  # 给进度条赋值

    def initFrames(self):
        self.NetRun_button = self.ui.NetRun
        self.DataProcess_button = self.ui.DataProcess
        self.DeleteSign_button = self.ui.DeleteSign
        self.TestRecord_button = self.ui.TestRecord
        self.ReadFile_button = self.ui.ReadFile  # 读取文件按钮
        self.RunCondition = self.ui.RunCondition  # RunCondition输出框
        self.UserDictWidget = self.ui.tableWidget  # 用户字典表格
        self.DataDisWidget = self.ui.RecordTableWidget  # 指标数据表格
        self.UserDictWidget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)  # 自动调整表格列宽
        self.DataDisWidget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)  # 自动调整表格列宽
        self.UserDictWidget.setHorizontalHeaderLabels(['特征名称', '存储标记'])
        self.DataDisWidget.setHorizontalHeaderLabels(['MAE', 'RMSE', 'MRE'])
        self.RecordTXT = read_EvaluationRecordTxt_files(file_path='FitRecord.txt')
        self.progressBar = self.ui.progressBar  # 进度条
        for row in range(66):
            if row == 65:
                self.DataDisWidget.setVerticalHeaderItem(row, QTableWidgetItem('平均值'))
            else:
                self.DataDisWidget.setVerticalHeaderItem(row,
                                                         QTableWidgetItem(f'区域_{self.RecordTXT[row]}'))  # 修改表格行号名称
        self.ProgressBar = self.ui.progressBar  # 进度条

    def initModels(self):
        self.ModelsDict = {}
        self.FitTXT = read_FitTxt_files(file_path=resolve_data_path('fit_record'))
        modelfiles = glob.glob(os.path.join(resolve_data_path('trained_model'), 'model_*_*.model'))
        modelfiles.sort()
        if not modelfiles:
            print(f'[错误] 未找到任何模型文件，请检查目录: {resolve_data_path("trained_model")}')
        # print(modelfiles)
        for index, model in enumerate(modelfiles):
            _, Row, ColWithDot = model.split('_')
            Col, _ = ColWithDot.split('.')
            LandMask = torch.FloatTensor(
                np.load(os.path.join(resolve_data_path('land_mask'), f'{Row}_{Col}.npy'))
            ).to(get_device())
            SSDAverage = torch.FloatTensor(
                np.load(os.path.join(resolve_data_path('ssd_average'), f'{Row}_{Col}.npy'))
            ).to(get_device())
            a_input = self.FitTXT[f'{Row}_{Col}']['a']
            b_input = self.FitTXT[f'{Row}_{Col}']['b']
            c_input = self.FitTXT[f'{Row}_{Col}']['c']
            model_instance = Model(predict_feature_location_avg=SSDAverage, land_mask=LandMask,
                                   a=a_input, b=b_input, c=c_input)
            print(f'Loading {model}')
            model_instance.load_parameters(model)
            self.ModelsDict[f'model_{Row}_{Col}'] = model_instance
        print('All Models Loaded')

    def Args_Update(self):  # 获取输入参数
        self.NcInput = self.ui.NcPath  # NC路径
        self.FeatureInput = self.ui.FeatureName  # 特征名称
        self.SignInput = self.ui.SaveSign  # 存储标记
        self.SignDeleted = self.ui.DeleteSignNeeded  # 待删除标记
        self.FeatureDeleted = self.ui.DeleteFeatureNeeded  # 待删除特征
        self.SignPredicted = self.ui.PredictSign  # 预测标记
        self.PreStartDay = self.ui.PreStartDay  # 选择的预测开始日期
        self.grid_list = [self.ui.gridLayout_1, self.ui.gridLayout_2,
                          self.ui.gridLayout_3, self.ui.gridLayout_4,
                          self.ui.gridLayout_5, self.ui.gridLayout_6,
                          self.ui.gridLayout_7]  # 要显示结果图的栅格布局

    def UserDictWidgetUpdate(self, UserDict):
        self.UserDictWidget.clearContents()  # 清空表格中原有内容，适应用户字典的新内容
        UserDictWidgetRows = len(UserDict) if len(UserDict) > 10 else 10
        self.UserDictWidget.setRowCount(UserDictWidgetRows)  # 实时更新表格行数上限
        # print(UserDict)
        row = 0
        for key, value in UserDict.items():
            key_item = QTableWidgetItem(key)
            FeatureName = key_item.text().split('_')[0]
            SignName = key_item.text().split('_')[1]
            self.UserDictWidget.setItem(row, 0, QTableWidgetItem(FeatureName))
            self.UserDictWidget.setItem(row, 1, QTableWidgetItem(SignName))
            row += 1

    def NcDataProcess_run(self):
        self.Args_Update()
        UserInput = {"fname": self.FeatureInput.currentText(), "NCpath": self.NcInput.text(),
                     "Sign": self.SignInput.text()}
        inFeature = UserInput['fname']
        inNc = UserInput['NCpath']
        inSignName = UserInput['Sign']
        # print(self.UserDict)
        self.RunCondition.setText(
            "数据预处理运行中，请稍等并暂停操作")
        self.RunCondition.repaint()
        self.NcDataProcess_thread.User_dataProcess_signal.emit(inFeature, inNc, inSignName, self.UserDict)

    def NcDataProcess_show(self, SignName, UserDict):  # 用于在运行情况框里进行输出显示和叠加
        self.UserDict = UserDict  # 更新用户字典
        self.RunCondition.setText(
            "已添加数据字段%s" % SignName)
        self.RunCondition.append(f'已有数据字段更新为{str(self.UserDict)}')
        self.RunCondition.repaint()
        self.UserDictWidgetUpdate(self.UserDict)  # 更新用户字典对应表格

    def network_run(self):  # 实现network运行逻辑
        self.Args_Update()
        self.RunCondition.setText(
            "网络预测运行中，请稍等并暂停操作")
        self.RunCondition.repaint()
        # print(self.PreStartDay.text())
        self.Network_thread.PredictSign_signal.emit(self.SignPredicted.text(), self.ModelsDict, self.PreStartDay.text())

    def network_show(self, PREDict, MAEDict, MREDict, YPreDict):  # 网络运行结果展示
        PREdata_list = []
        MAEdata_list = []
        MREdata_list = []
        YPredata_list = []
        YPre = [True, True,True,True,True,True,True]
        # print(PREDict)
        for day in range(7):
            PREdata = np.full((80, 80), 0.0)
            MAEdata = np.full((80, 80), 0.0)
            MREdata = np.full((80, 80), 0.0)
            YPredata = np.full((80, 80), 0.0)

            for key in PREDict.keys():
                if len(PREDict[key]) != 0:
                    pre = PREDict[key][day, :, :]
                    PREdata[int(key[0]) * 8: (int(key[0]) + 1) * 8, int(key[2]) * 8: (int(key[2]) + 1) * 8] = pre.astype(
                        float)
            for key in MAEDict.keys():
                if len(MAEDict[key]) != 0:
                    mae = MAEDict[key][day, :, :]
                    MAEdata[int(key[0]) * 8: (int(key[0]) + 1) * 8, int(key[2]) * 8: (int(key[2]) + 1) * 8] = mae.astype(
                        float)
            for key in MREDict.keys():
                if len(MREDict[key]) != 0:
                    mre = MREDict[key][day, :, :]
                    MREdata[int(key[0]) * 8: (int(key[0]) + 1) * 8, int(key[2]) * 8: (int(key[2]) + 1) * 8] = mre.astype(
                        float)

            for key in YPreDict.keys():
                if len(PREDict[key]) == 0 and len(YPreDict[key]) != 0:
                    y_pre = YPreDict[key][day, :, :]
                    YPredata[int(key[0]) * 8: (int(key[0]) + 1) * 8, int(key[2]) * 8: (int(key[2]) + 1) * 8] = y_pre.astype(
                            float)
                else:
                    YPre[day] = False

            PREdata[PREdata == 0] = np.nan
            PREdata_list.append(PREdata)
            MAEdata[MAEdata == 0] = np.nan
            MAEdata_list.append(MAEdata)
            MREdata[MREdata == 0] = np.nan
            MREdata_list.append(MREdata)
            YPredata[YPredata == 0] = np.nan
            YPredata_list.append(YPredata)

        PREdata_min = np.min([np.nanmin(PREdata_day) for PREdata_day in PREdata_list])
        PREdata_max = np.max([np.nanmax(PREdata_day) for PREdata_day in PREdata_list])
        MAEdata_min = np.min([np.nanmin(MAEdata_day) for MAEdata_day in MAEdata_list])
        MAEdata_max = np.max([np.nanmax(MAEdata_day) for MAEdata_day in MAEdata_list])
        MREdata_min = np.min([np.nanmin(MREdata_day) for MREdata_day in MREdata_list])
        MREdata_max = np.max([np.nanmax(MREdata_day) for MREdata_day in MREdata_list])
        YPredata_min = np.min([np.nanmin(YPredata_day) for YPredata_day in YPredata_list])
        YPredata_max = np.max([np.nanmax(YPredata_day) for YPredata_day in YPredata_list])

        progress = 93
        for day in range(7):
            # if self.grid_list[day].layout().count() > 0:
            #     oldcanvas = self.grid_list[day].layout().itemAt(0).widget()
            #     oldcanvas.deleteLater()
            while self.grid_list[day].layout().count():
                oldcanvas = self.grid_list[day].layout().takeAt(0)


            PREdata = PREdata_list[day]
            MAEdata = MAEdata_list[day]
            PACCdata = 1 - MREdata_list[day]
            YPredata = YPredata_list[day]
            # print(YPre)
            # 绘制YPredata
            if YPre[day]:
                # 创建一个只有一个子图的图像
                p_fig, p_axs = plt.subplots(figsize=(3, 3), dpi=440)
                p_im4 = p_axs.imshow(YPredata, cmap='jet', vmin=YPredata_min, vmax=YPredata_max)
                p_bar4 = plt.colorbar(p_im4, ax=p_axs, shrink=0.8, aspect=10, pad=0.03)
                p_bar4.formatter = FormatStrFormatter('%0.4f')
                p_bar4.ax.yaxis.set_tick_params(labelsize=2)
                p_axs.axis('off')
                p_fig.subplots_adjust(left=0, right=0.9, top=1, bottom=0)
                p_fig_display = FigureCanvas(p_fig)  # 创建FigureCanvas对象
                self.grid_list[day].addWidget(p_fig_display)  # 显示图像
            else:
                # 创建一个包含四个子图的图像对象
                fig, axs = plt.subplots(2, 2, figsize=(6, 6), dpi=80)

                # 绘制PREdata
                im1 = axs[0, 1].imshow(PREdata, cmap='jet', vmin=PREdata_min, vmax=PREdata_max)
                bar1 = plt.colorbar(im1, ax=axs[0, 1], shrink=0.8, aspect=10, pad=0.03)
                bar1.formatter = FormatStrFormatter('%0.4f')
                bar1.ax.yaxis.set_tick_params(labelsize=10)
                axs[0, 1].set_title('PRE')
                axs[0, 1].title.set_fontsize(16)
                axs[0, 1].axis('off')
                # 绘制MAEdata
                im2 = axs[1, 0].imshow(MAEdata, cmap='jet', vmin=MAEdata_min, vmax=MAEdata_max)
                bar2 = plt.colorbar(im2, ax=axs[1, 0], shrink=0.8, aspect=10, pad=0.03)
                bar2.formatter = FormatStrFormatter('%0.4f')
                bar2.ax.yaxis.set_tick_params(labelsize=10)
                axs[1, 0].set_title('MAE')
                axs[1, 0].title.set_fontsize(16)
                axs[1, 0].axis('off')

                # Regional Division
                im3 = plt.imread(resolve_data_path('region_png'))
                axs[0, 0].imshow(im3)
                axs[0, 0].set_title('Regional Division')
                axs[0, 0].title.set_fontsize(16)
                axs[0, 0].axis('off')
                #
                # 绘制MREdata
                im4 = axs[1, 1].imshow(PACCdata, cmap='jet', vmin=1 - MREdata_max, vmax=1 - MREdata_min)
                bar4 = plt.colorbar(im4, ax=axs[1, 1], shrink=0.8, aspect=10, pad=0.03)
                bar4.formatter = FormatStrFormatter('%0.4f')
                bar4.ax.yaxis.set_tick_params(labelsize=10)
                axs[1, 1].set_title('PACC')
                axs[1, 1].title.set_fontsize(16)
                axs[1, 1].axis('off')

                # 调整布局
                axs[0, 0].title.set_position([0.5, -0.1])
                axs[0, 1].title.set_position([0.5, -0.1])
                axs[1, 0].title.set_position([0.5, -0.1])
                axs[1, 1].title.set_position([0.5, -0.1])
                fig_display = FigureCanvas(fig)  # 创建FigureCanvas对象
                self.grid_list[day].addWidget(fig_display)
            self.ProgressShow(progress)  # 模型预测完成后图像显示还需要一定时间，因此将图像显示前面当作最终进度
            progress += 1

        self.RunCondition.setText(
            "网络运行结束，预测值绘图已显示")
        self.RunCondition.repaint()
        self.ProgressShow(100)

    def DeleteSign_run(self):
        self.Args_Update()
        fname = self.FeatureDeleted.currentText()
        fSign = self.SignDeleted.text()
        self.RunCondition.setText(
            "数据删除中，请稍等并不要操控界面")
        self.RunCondition.repaint()
        self.DeleteSign_thread.DeleteSign_signal.emit(fname, fSign, self.UserDict)

    def DeleteSign_show(self, Deletedfolderlist, Deletednpy, UserDict):  # 用于在运行情况框里进行输出显示和叠加
        self.RunCondition.setText(
            f'{Deletedfolderlist[0]},{Deletedfolderlist[1]},{Deletedfolderlist[2]}')
        self.RunCondition.append(f'{Deletednpy}')
        self.RunCondition.repaint()
        self.UserDict = UserDict  # 更新用户字典
        self.UserDictWidgetUpdate(self.UserDict)  # 更新用户字典对应表格

    def DataDisWidgetUpdate(self):
        self.DataDisWidget.clearContents()  # 清空表格中原有内容，适应指标数据的新内容
        text_list = []
        with open('EvaluationRecord.txt', 'r', encoding='utf-8') as file:
            for line in file:
                numbers = re.findall(r'\b[\d._]+', line)  # 正则表达式提取数字,读取有下划线或者小数点的数字
                text_list.append(numbers)  # 将每一行数据填充到列表中
        # self.DataDisWidget.setRowCount(len(text_list) + 1)                  # 实时更新表格行数上限
        # if len(text_list) > 65:
        #     m_row = len(text_list) - 65
        #     while m_row < len(text_list):
        #         self.DataDisWidget.setVerticalHeaderItem(m_row, QTableWidgetItem(f'区域_{m_row + 1}'))    # 增加行号
        #         m_row += 1
        #     self.DataDisWidget.setVerticalHeaderItem(m_row, QTableWidgetItem('平均值'))
        # print(text_list)
        # mean_train_loss_mae = round(np.mean(np.array(text_list)[:, 1].astype(float)), 6)
        mean_test_loss_mae = round(np.mean(np.array(text_list)[:, 1].astype(float)), 6)
        mean_test_rmse = round(np.mean(np.array(text_list)[:, 2].astype(float)), 6)
        mean_test_mre = round(np.mean(np.array(text_list)[:, 3].astype(float)), 6)
        for row in range(len(text_list)):
            for col in range(3):
                number = QTableWidgetItem(text_list[row][col + 1])  # 填充每个区域数据
                number.setTextAlignment(Qt.AlignCenter)
                self.DataDisWidget.setItem(row, col, number)
        # 依次填充平均值
        # mean_train_loss_mae = QTableWidgetItem(str(mean_train_loss_mae))
        # mean_train_loss_mae.setTextAlignment(Qt.AlignCenter)
        mean_test_loss_mae = QTableWidgetItem(str(mean_test_loss_mae))
        mean_test_loss_mae.setTextAlignment(Qt.AlignCenter)
        mean_test_rmse = QTableWidgetItem(str(mean_test_rmse))
        mean_test_rmse.setTextAlignment(Qt.AlignCenter)
        mean_test_mre = QTableWidgetItem(str(mean_test_mre))
        mean_test_mre.setTextAlignment(Qt.AlignCenter)
        # self.DataDisWidget.setItem(len(text_list), 0, mean_train_loss_mae)
        self.DataDisWidget.setItem(len(text_list), 0, mean_test_loss_mae)
        self.DataDisWidget.setItem(len(text_list), 1, mean_test_rmse)
        self.DataDisWidget.setItem(len(text_list), 2, mean_test_mre)
        self.RunCondition.setText(
            "测试集已覆盖，各指标已显示")
        self.RunCondition.repaint()

    def PredictSave(self, PreDict, MAEDict, MREdict, YPreDict):  # 网络运行结果展示
        with pd.ExcelWriter('PreSSD.xlsx', engine='xlsxwriter') as excel_writer:
            for day in range(7):
                data = np.full((80, 80), np.nan)  # 定义准备进行填充的80*80的矩阵
                for key in PreDict.keys():
                    if len(PreDict[key]) != 0:
                        pre = PreDict[key][day]
                    else:
                        pre = YPreDict[key][day]
                    pre[pre < 1000] = 0  # 预测值小于400的置为0，即不显示
                    data[int(key[0]) * 8: (int(key[0]) + 1) * 8,
                    int(key[2]) * 8: (int(key[2]) + 1) * 8] = pre  # 填充对应区域的预测值
                df = pd.DataFrame(data)
                df.to_excel(excel_writer, sheet_name=f'day{day + 1}', index=False, header=False)

    # 进度条显示增长函数(设置为静态方便被调用)
    def ProgressShow(self, value):
        current_progress = value
        # print(f"Current Progress: {current_progress}%")
        self.progressBar.setValue(current_progress)
        # if current_progress >= 100:
        #     self.progressBar.setValue(0)
        # time.sleep(0.5)  # 每半秒检查一次进度

    # 选择文件
    def readFile(self):
        # self指向自身，"Open File"为文件名，"./"为当前路径，最后为文件类型筛选器
        self.Args_Update()
        fname, ftype = QFileDialog.getOpenFileName(self, "Open File", "./NC/", "(*.nc)")  # 如果添加一个内容则需要加两个分号
        # 该方法返回一个tuple,里面有两个内容，第一个是路径， 第二个是要打开文件的类型，所以用两个变量去接受
        # 如果用户主动关闭文件对话框，则返回值为空
        file_name = re.split('\\/', fname)[-1]
        if file_name:
            self.NcInput.setText('NC/' + file_name)
        # print(file_name)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    GAN_ui = UI()
    GAN_ui.ui.show()
    app.exec()
