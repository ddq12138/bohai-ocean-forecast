import threading
import time
from Tools import *
import netCDF4 as nc
import numpy as np
import os
import shutil
import glob
import re
from scipy.interpolate import griddata
from vmdpy import VMD
from scipy.interpolate import interp1d
from PyQt5.Qt import pyqtSignal
from UI import UI
################## !!!!!!!!!!!!!!!!!!!!!!!! ###############
# todo：本文件使用时，海域筛选和mask文件应已筛选好，存储到某一位置中，不用重新生成，也不需要fit参数
# todo：该文件仅用于读取用户nc，将其中数据转化为.npy和对应txt！！！！！！
################## !!!!!!!!!!!!!!!!!!!!!!!! ###############

class TaskProgress:
    def __init__(self):
        self.progress = 0
        self.lock = threading.Lock()

    def update_progress(self, new_progress, BarProgress_signal):
        with self.lock:
            self.progress = new_progress
            BarProgress_signal.emit(int(self.progress))
            # if self.progress == 100:
            #     self.progress = 0

    def get_progress(self):
        with self.lock:
            return self.progress

def Feature_NC_name(feature_class_name):
    """
    输入要处理的特征名，返回NC中对应的特征名，用于从NC中取数据
    :param feature_class_name:
    :return:
    """
    Feature_name_dict = {'SST': 'analysed_sst', 'SSS': 'sos', 'SSD': 'dos'}
    Feature_name_up_status = '大写' if feature_class_name.isupper() else '不全为大写'
    Feature_name = Feature_name_dict[feature_class_name] if feature_class_name in Feature_name_dict.keys() else 'NOT IN'
    return Feature_name, Feature_name_up_status


def NcData_Process(input_feature_name, input_nc, input_SignName, ProgressTracker, BarProgress_signal, NcDataProcess_receive_signal, UserDict):
    # 加载区域
    region_list = output_region_generate(0, 10)  # 区域list

    # NC
    feature_name_small = input_feature_name.lower()  # 输入特征转小写
    name, name_status = Feature_NC_name(feature_class_name=input_feature_name)  # 获取特征名称，错误则抛出字符串

    if name_status == '不全为大写':  # todo：后续把这改成弹窗报警
        print(name_status)

    if name == 'NOT IN':  # todo：后续把这改成弹窗报警
        print('弹窗')

    nc_file = nc.Dataset(input_nc, 'r')
    data = nc_file.variables[name][:].filled(0)
    # print('datashape:', data.shape)
    if data.ndim == 4:  # SSD/SSS
        data = np.squeeze(data, axis=1)
        # print('datashape:', data.shape)
    nc_file.close()
    dataDayNum = data.shape[0]  # 数据总长度
    # print('dataNum:', dataDayNum)
    nc_folder_name = feature_name_small + "_BOHAI"
    os.makedirs(os.path.join('UserData', nc_folder_name), exist_ok=True)
    for i in range(data.shape[0]):
        np.save(os.path.join('UserData', nc_folder_name, f'array_{i + 1}.npy'), data[i])
    print('NC finish')  # todo:是否考虑数据的删除和已存在数据时不重新制作数据？
    ProcessText = 10
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # TURN
    original_data_list = glob_dir_to_list(folder_dir=os.path.join('UserData', nc_folder_name))
    os.makedirs(os.path.join('UserData', nc_folder_name + '_turned'), exist_ok=True)
    turn(data_list=original_data_list, save_dir=os.path.join('UserData', nc_folder_name + '_turned'))
    print('TURN finish')
    ProcessText = 20
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Interpolation96
    example = np.load(os.path.join('UserData', nc_folder_name + '_turned', 'array_1.npy'))
    input_folder = os.path.join('UserData', nc_folder_name + '_turned')
    output_folder = os.path.join('UserData', nc_folder_name + '_turned_80')
    if example.shape[0] == 80:
        os.makedirs(output_folder, exist_ok=True)
        files = os.listdir(input_folder)
        for file in files:
            source_file = os.path.join(input_folder, file)
            destination_file = os.path.join(output_folder, file)
            shutil.copy2(source_file, destination_file)
        print('Do not need interpolate，Copy finished')
    elif example.shape[0] == 96:
        # 96to80
        os.makedirs(output_folder, exist_ok=True)
        for i in range(1, dataDayNum + 1):
            input_file = os.path.join(input_folder, f"array_{i}.npy")
            data = np.load(input_file)
            x = np.linspace(0, 95, 96)
            y = np.linspace(0, 95, 96)
            xv, yv = np.meshgrid(x, y)
            new_x = np.linspace(0, 95, 80)
            new_y = np.linspace(0, 95, 80)
            new_xv, new_yv = np.meshgrid(new_x, new_y)
            points = np.vstack((xv.ravel(), yv.ravel())).T
            values = data.ravel()
            data_interp = griddata(points, values, (new_xv, new_yv), method='nearest')
            data_interp[np.isnan(data_interp)] = 0
            output_file = os.path.join(output_folder, f"array_{i}.npy")
            np.save(output_file, data_interp)
        print('Interpolation finish')
    elif example.shape[0] == 32:
        # 32to80
        os.makedirs(output_folder, exist_ok=True)
        for i in range(1, dataDayNum + 1):
            input_file = os.path.join(input_folder, f"array_{i}.npy")
            data = np.load(input_file)
            x = np.linspace(0, 31, 32)
            y = np.linspace(0, 31, 32)
            xv, yv = np.meshgrid(x, y)
            new_x = np.linspace(0, 31, 80)
            new_y = np.linspace(0, 31, 80)
            new_xv, new_yv = np.meshgrid(new_x, new_y)
            points = np.vstack((xv.ravel(), yv.ravel())).T
            values = data.ravel()
            data_interp = griddata(points, values, (new_xv, new_yv), method='nearest')
            data_interp[np.isnan(data_interp)] = 0
            output_file = os.path.join(output_folder, f"array_{i}.npy")
            np.save(output_file, data_interp)
        print('Interpolation finish')
    ProcessText = 30
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Average Temperature
    sum_array = np.zeros((80, 80))
    for file_name in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80')):
        if file_name.endswith('.npy'):
            array = np.load(os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80'), file_name))
            sum_array += array
    average_array = sum_array / dataDayNum
    np.save(os.path.join('UserData', feature_name_small + '_avg_array_80' + '_' + input_SignName), average_array)
    print('Average Temperature finish')
    ProcessText = 40
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Deta Create
    mean_array = np.load(os.path.join('UserData', feature_name_small + '_avg_array_80' + '_' + input_SignName + '.npy'))
    os.makedirs(os.path.join('UserData', nc_folder_name + '_turned_80_det'), exist_ok=True)
    file_list = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80')) if f.endswith('.npy')]
    for file_name in file_list:
        current_array = np.load(os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80'), file_name))
        result_array = current_array - mean_array
        result_file_name = file_name.split('.')[0] + '.npy'
        np.save(os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det'), result_file_name),
                result_array)
    print('Deta Create finish')
    ProcessText = 50
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # SSD VMD
    VMDLabel = False
    if feature_name_small != 'ssd':
        print('Do not need interpolate，WithoutVMD finished')
    else:
        VMDLabel = True
        # SSD VMD
        original_SSD_deta_data = os.path.join('UserData', nc_folder_name + '_turned_80_det')
        total_days = dataDayNum
        height, width = 80, 80
        all_data = np.zeros((total_days, height, width))
        for day in range(1, total_days + 1):
            npy_path = f"{original_SSD_deta_data}/array_{day}.npy"
            all_data[day - 1] = np.load(npy_path)
        print(all_data.shape)
        K = 3
        alpha = 2000
        tau = 0
        DC = 0
        init = 1
        tol = 1e-7
        modes = np.zeros((K, total_days, height, width))
        for l in range(height):
            for j in range(width):
                signal = all_data[:, l, j]
                u, _, _ = VMD(signal, alpha, tau, K, DC, init, tol)
                for k in range(K):
                    if len(u[k]) != total_days:
                        # print(f"Error at position ({l},{j}): Expected length {total_days}, but got {len(u[k])}")  # todo:检查这里有没有问题
                        original_indices = np.arange(len(u[k]))
                        new_indices = np.linspace(0, len(u[k]) - 1, total_days)
                        interpolator = interp1d(original_indices, u[k], kind='linear', fill_value="extrapolate")
                        modes[k, :, l, j] = interpolator(new_indices)
                    else:
                        modes[k, :, l, j] = u[k]
        for k in range(K):
            os.makedirs(os.path.join(original_SSD_deta_data + '_VMD_' + f'mode{k + 1}'), exist_ok=True)
            for SingleData in range(modes[k].shape[0]):
                np.save(os.path.join(original_SSD_deta_data + '_VMD_' + f'mode{k + 1}', f'array_{SingleData + 1}.npy'),
                        modes[k][SingleData])
        print('Deta Create finish')
    ProcessText = 60
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Slice Deta & Mask
    if not VMDLabel:
        os.makedirs(os.path.join('UserData', nc_folder_name + '_turned_80_det_sliced_8' + '_' + input_SignName),
                    exist_ok=True)
        files = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det')) if
                 f.endswith('.npy')]
        files.sort()
        for index, filename in enumerate(files):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det'), filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData', nc_folder_name + '_turned_80_det_sliced_8' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
    else:
        os.makedirs(os.path.join('UserData',
                                 nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode1' + '_' + input_SignName),
                    exist_ok=True)
        os.makedirs(os.path.join('UserData',
                                 nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode2' + '_' + input_SignName),
                    exist_ok=True)
        os.makedirs(os.path.join('UserData',
                                 nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode3' + '_' + input_SignName),
                    exist_ok=True)
        files1 = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode1'))
                  if
                  f.endswith('.npy')]
        files1.sort()
        files2 = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode2'))
                  if
                  f.endswith('.npy')]
        files2.sort()
        files3 = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode3'))
                  if
                  f.endswith('.npy')]
        files3.sort()
        for index, filename in enumerate(files1):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode1'),
                                     filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData',
                                     nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode1' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
        for index, filename in enumerate(files2):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode2'),
                                     filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData',
                                     nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode2' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
        for index, filename in enumerate(files3):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode3'),
                                     filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData',
                                     nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode3' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
    print('Slice Deta & Mask finish')
    ProcessText = 70
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Deta TXT Create
    if not VMDLabel:
        input_folder_feature_list = [feature_name_small]
        output_folder_feature_list = [input_feature_name]
        output_root_folder_path_list = ['BOHAI_turned_80_det_sliced_8' + '_' + input_SignName]
        for f_index, feature in enumerate(input_folder_feature_list):
            for name in output_root_folder_path_list:
                txt_root_folder = os.path.join('UserData', feature + '_' + name)
                os.makedirs(txt_root_folder, exist_ok=True)
                path = os.path.join('UserData', feature + '_' + name) + '/'
                file_list = sorted(glob.glob(path + '*/' + '*.npy'),
                                   key=lambda x: int(x.split('_')[-1].split('.')[0]))
                for region in region_list:
                    # print('Feature:', feature, 'Now Region:', region)
                    region_single_list = []
                    for time_region in file_list:
                        if region in re.split(r'[\\/]', time_region)[-2]:
                            region_single_list.append(time_region)
                    txt_name = region + '_' + output_folder_feature_list[f_index] + '.txt'
                    txt_path = txt_root_folder + '/' + txt_name
                    with open(txt_path, 'w') as f_txt:
                        for item_index, item in enumerate(region_single_list):
                            f_txt.write("%s\n" % item) if item_index != dataDayNum - 1 else f_txt.write("%s" % item)
    else:
        input_folder_feature_list = [feature_name_small]
        output_folder_feature_list = [input_feature_name]
        output_root_folder_path_list = ['BOHAI_turned_80_det_sliced_8' + '_' + 'VMDmode1' + '_' + input_SignName,
                                        'BOHAI_turned_80_det_sliced_8' + '_' + 'VMDmode2' + '_' + input_SignName,
                                        'BOHAI_turned_80_det_sliced_8' + '_' + 'VMDmode3' + '_' + input_SignName]
        for f_index, feature in enumerate(input_folder_feature_list):
            for name in output_root_folder_path_list:
                txt_root_folder = os.path.join('UserData', feature + '_' + name)
                os.makedirs(txt_root_folder, exist_ok=True)
                path = os.path.join('UserData', feature + '_' + name) + '/'
                file_list = sorted(glob.glob(path + '*/' + '*.npy'),
                                   key=lambda x: int(x.split('_')[-1].split('.')[0]))
                for region in region_list:
                    # print('Feature:', feature, 'Now Region:', region)
                    region_single_list = []
                    for time_region in file_list:
                        # print(time_region)
                        if region in re.split(r'[\\/]', time_region)[-2]:
                            region_single_list.append(time_region)
                    txt_name = region + '_' + output_folder_feature_list[f_index] + '.txt'
                    txt_path = txt_root_folder + '/' + txt_name
                    with open(txt_path, 'w') as f_txt:
                        for item_index, item in enumerate(region_single_list):
                            f_txt.write("%s\n" % item) if item_index != dataDayNum - 1 else f_txt.write("%s" % item)

    print('Deta TXT Create finish')
    ProcessText = 80
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Delete
    _ = delete_directory(directory=os.path.join('UserData', nc_folder_name))
    _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned'))
    # _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80'))
    _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det'))
    _ = delete_npy_file(file_path=os.path.join('UserData',
                                               feature_name_small + '_avg_array_80_' + input_SignName + '.npy'))
    if VMDLabel:
        _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_mode1'))
        _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_mode2'))
        _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_mode3'))
    ProcessText = 90
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # End
    ProcessText = 100
    ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    NcDataProcess_receive_signal.emit(input_SignName, UserDict)

def KnownNcData_Process(input_feature_name, input_nc, input_SignName, ProgressTracker):
    # 加载区域
    region_list = output_region_generate(0, 10)  # 区域list

    # NC
    feature_name_small = input_feature_name.lower()  # 输入特征转小写
    name, name_status = Feature_NC_name(feature_class_name=input_feature_name)  # 获取特征名称，错误则抛出字符串

    if name_status == '不全为大写':  # todo：后续把这改成弹窗报警
        print(name_status)

    if name == 'NOT IN':  # todo：后续把这改成弹窗报警
        print('弹窗')

    nc_file = nc.Dataset(input_nc, 'r')
    data = nc_file.variables[name][:].filled(0)
    # print('datashape:', data.shape)
    if data.ndim == 4:  # SSD/SSS
        data = np.squeeze(data, axis=1)
        # print('datashape:', data.shape)
    nc_file.close()
    dataDayNum = data.shape[0]  # 数据总长度
    # print('dataNum:', dataDayNum)
    nc_folder_name = feature_name_small + "_BOHAI"
    os.makedirs(os.path.join('UserData', nc_folder_name), exist_ok=True)
    for i in range(data.shape[0]):
        np.save(os.path.join('UserData', nc_folder_name, f'array_{i + 1}.npy'), data[i])
    print('NC finish')  # todo:是否考虑数据的删除和已存在数据时不重新制作数据？
    ProcessText = 10
    ProgressTracker.update_progress(ProcessText)

    # TURN
    original_data_list = glob_dir_to_list(folder_dir=os.path.join('UserData', nc_folder_name))
    os.makedirs(os.path.join('UserData', nc_folder_name + '_turned'), exist_ok=True)
    turn(data_list=original_data_list, save_dir=os.path.join('UserData', nc_folder_name + '_turned'))
    print('TURN finish')
    ProcessText = 20
    ProgressTracker.update_progress(ProcessText)

    # Interpolation96
    example = np.load(os.path.join('UserData', nc_folder_name + '_turned', 'array_1.npy'))
    input_folder = os.path.join('UserData', nc_folder_name + '_turned')
    output_folder = os.path.join('UserData', nc_folder_name + '_turned_80')
    if example.shape[0] == 80:
        os.makedirs(output_folder, exist_ok=True)
        files = os.listdir(input_folder)
        for file in files:
            source_file = os.path.join(input_folder, file)
            destination_file = os.path.join(output_folder, file)
            shutil.copy2(source_file, destination_file)
        print('Do not need interpolate，Copy finished')
    elif example.shape[0] == 96:
        # 96to80
        os.makedirs(output_folder, exist_ok=True)
        for i in range(1, dataDayNum + 1):
            input_file = os.path.join(input_folder, f"array_{i}.npy")
            data = np.load(input_file)
            x = np.linspace(0, 95, 96)
            y = np.linspace(0, 95, 96)
            xv, yv = np.meshgrid(x, y)
            new_x = np.linspace(0, 95, 80)
            new_y = np.linspace(0, 95, 80)
            new_xv, new_yv = np.meshgrid(new_x, new_y)
            points = np.vstack((xv.ravel(), yv.ravel())).T
            values = data.ravel()
            data_interp = griddata(points, values, (new_xv, new_yv), method='nearest')
            data_interp[np.isnan(data_interp)] = 0
            output_file = os.path.join(output_folder, f"array_{i}.npy")
            np.save(output_file, data_interp)
        print('Interpolation finish')
    elif example.shape[0] == 32:
        # 32to80
        os.makedirs(output_folder, exist_ok=True)
        for i in range(1, dataDayNum + 1):
            input_file = os.path.join(input_folder, f"array_{i}.npy")
            data = np.load(input_file)
            x = np.linspace(0, 31, 32)
            y = np.linspace(0, 31, 32)
            xv, yv = np.meshgrid(x, y)
            new_x = np.linspace(0, 31, 80)
            new_y = np.linspace(0, 31, 80)
            new_xv, new_yv = np.meshgrid(new_x, new_y)
            points = np.vstack((xv.ravel(), yv.ravel())).T
            values = data.ravel()
            data_interp = griddata(points, values, (new_xv, new_yv), method='nearest')
            data_interp[np.isnan(data_interp)] = 0
            output_file = os.path.join(output_folder, f"array_{i}.npy")
            np.save(output_file, data_interp)
        print('Interpolation finish')
    ProcessText = 30
    #ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Average Temperature
    sum_array = np.zeros((80, 80))
    for file_name in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80')):
        if file_name.endswith('.npy'):
            array = np.load(os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80'), file_name))
            sum_array += array
    average_array = sum_array / dataDayNum
    np.save(os.path.join('UserData', feature_name_small + '_avg_array_80' + '_' + input_SignName), average_array)
    print('Average Temperature finish')
    ProcessText = 40
    #ProgressTracker.update_progress(ProcessText, BarProgress_signal)

    # Deta Create
    mean_array = np.load(os.path.join('UserData', feature_name_small + '_avg_array_80' + '_' + input_SignName + '.npy'))
    os.makedirs(os.path.join('UserData', nc_folder_name + '_turned_80_det'), exist_ok=True)
    file_list = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80')) if f.endswith('.npy')]
    for file_name in file_list:
        current_array = np.load(os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80'), file_name))
        result_array = current_array - mean_array
        result_file_name = file_name.split('.')[0] + '.npy'
        np.save(os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det'), result_file_name),
                result_array)
    print('Deta Create finish')
    ProcessText = 50
    ProgressTracker.update_progress(ProcessText)

    # SSD VMD
    VMDLabel = False
    if feature_name_small != 'ssd':
        print('Do not need interpolate，WithoutVMD finished')
    else:
        VMDLabel = True
        # SSD VMD
        original_SSD_deta_data = os.path.join('UserData', nc_folder_name + '_turned_80_det')
        total_days = dataDayNum
        height, width = 80, 80
        all_data = np.zeros((total_days, height, width))
        for day in range(1, total_days + 1):
            npy_path = f"{original_SSD_deta_data}/array_{day}.npy"
            all_data[day - 1] = np.load(npy_path)
        print(all_data.shape)
        K = 3
        alpha = 2000
        tau = 0
        DC = 0
        init = 1
        tol = 1e-7
        modes = np.zeros((K, total_days, height, width))
        for l in range(height):
            for j in range(width):
                signal = all_data[:, l, j]
                u, _, _ = VMD(signal, alpha, tau, K, DC, init, tol)
                for k in range(K):
                    if len(u[k]) != total_days:
                        # print(f"Error at position ({l},{j}): Expected length {total_days}, but got {len(u[k])}")  # todo:检查这里有没有问题
                        original_indices = np.arange(len(u[k]))
                        new_indices = np.linspace(0, len(u[k]) - 1, total_days)
                        interpolator = interp1d(original_indices, u[k], kind='linear', fill_value="extrapolate")
                        modes[k, :, l, j] = interpolator(new_indices)
                    else:
                        modes[k, :, l, j] = u[k]
        for k in range(K):
            os.makedirs(os.path.join(original_SSD_deta_data + '_VMD_' + f'mode{k + 1}'), exist_ok=True)
            for SingleData in range(modes[k].shape[0]):
                np.save(os.path.join(original_SSD_deta_data + '_VMD_' + f'mode{k + 1}', f'array_{SingleData + 1}.npy'),
                        modes[k][SingleData])
        print('Deta Create finish')
    ProcessText = 60
    ProgressTracker.update_progress(ProcessText)

    # Slice Deta & Mask
    if not VMDLabel:
        os.makedirs(os.path.join('UserData', nc_folder_name + '_turned_80_det_sliced_8' + '_' + input_SignName),
                    exist_ok=True)
        files = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det')) if
                 f.endswith('.npy')]
        files.sort()
        for index, filename in enumerate(files):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det'), filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData', nc_folder_name + '_turned_80_det_sliced_8' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
    else:
        os.makedirs(os.path.join('UserData',
                                 nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode1' + '_' + input_SignName),
                    exist_ok=True)
        os.makedirs(os.path.join('UserData',
                                 nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode2' + '_' + input_SignName),
                    exist_ok=True)
        os.makedirs(os.path.join('UserData',
                                 nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode3' + '_' + input_SignName),
                    exist_ok=True)
        files1 = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode1'))
                  if
                  f.endswith('.npy')]
        files1.sort()
        files2 = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode2'))
                  if
                  f.endswith('.npy')]
        files2.sort()
        files3 = [f for f in os.listdir(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode3'))
                  if
                  f.endswith('.npy')]
        files3.sort()
        for index, filename in enumerate(files1):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode1'),
                                     filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData',
                                     nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode1' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
        for index, filename in enumerate(files2):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode2'),
                                     filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData',
                                     nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode2' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
        for index, filename in enumerate(files3):
            file_path = os.path.join(os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_' + 'mode3'),
                                     filename)
            data = np.load(file_path)
            for row in range(10):
                for col in range(10):
                    subfolder_name = f'{row}_{col}'
                    mask = np.load(os.path.join('RecordData/LandMaskData', subfolder_name + '.npy'))
                    block = data[row * 8:(row + 1) * 8, col * 8:(col + 1) * 8] * mask
                    subfolder_path = os.path.join(
                        os.path.join('UserData',
                                     nc_folder_name + '_turned_80_det_sliced_8' + '_' + 'VMDmode3' + '_' + input_SignName),
                        subfolder_name)
                    os.makedirs(subfolder_path, exist_ok=True)
                    block_filename = f'{row}_{col}_{index + 1}.npy'
                    block_path = os.path.join(subfolder_path, block_filename)
                    np.save(block_path, block)
    print('Slice Deta & Mask finish')
    ProcessText = 70
    ProgressTracker.update_progress(ProcessText)

    # Deta TXT Create
    if not VMDLabel:
        input_folder_feature_list = [feature_name_small]
        output_folder_feature_list = [input_feature_name]
        output_root_folder_path_list = ['BOHAI_turned_80_det_sliced_8' + '_' + input_SignName]
        for f_index, feature in enumerate(input_folder_feature_list):
            for name in output_root_folder_path_list:
                txt_root_folder = os.path.join('UserData', feature + '_' + name)
                os.makedirs(txt_root_folder, exist_ok=True)
                path = os.path.join('UserData', feature + '_' + name) + '/'
                file_list = sorted(glob.glob(path + '*/' + '*.npy'),
                                   key=lambda x: int(x.split('_')[-1].split('.')[0]))
                for region in region_list:
                    # print('Feature:', feature, 'Now Region:', region)
                    region_single_list = []
                    for time_region in file_list:
                        if region in re.split(r'[\\/]', time_region)[-2]:
                            region_single_list.append(time_region)
                    txt_name = region + '_' + output_folder_feature_list[f_index] + '.txt'
                    txt_path = txt_root_folder + '/' + txt_name
                    with open(txt_path, 'w') as f_txt:
                        for item_index, item in enumerate(region_single_list):
                            f_txt.write("%s\n" % item) if item_index != dataDayNum - 1 else f_txt.write("%s" % item)
    else:
        input_folder_feature_list = [feature_name_small]
        output_folder_feature_list = [input_feature_name]
        output_root_folder_path_list = ['BOHAI_turned_80_det_sliced_8' + '_' + 'VMDmode1' + '_' + input_SignName,
                                        'BOHAI_turned_80_det_sliced_8' + '_' + 'VMDmode2' + '_' + input_SignName,
                                        'BOHAI_turned_80_det_sliced_8' + '_' + 'VMDmode3' + '_' + input_SignName]
        for f_index, feature in enumerate(input_folder_feature_list):
            for name in output_root_folder_path_list:
                txt_root_folder = os.path.join('UserData', feature + '_' + name)
                os.makedirs(txt_root_folder, exist_ok=True)
                path = os.path.join('UserData', feature + '_' + name) + '/'
                file_list = sorted(glob.glob(path + '*/' + '*.npy'),
                                   key=lambda x: int(x.split('_')[-1].split('.')[0]))
                for region in region_list:
                    # print('Feature:', feature, 'Now Region:', region)
                    region_single_list = []
                    for time_region in file_list:
                        # print(time_region)
                        if region in re.split(r'[\\/]', time_region)[-2]:
                            region_single_list.append(time_region)
                    txt_name = region + '_' + output_folder_feature_list[f_index] + '.txt'
                    txt_path = txt_root_folder + '/' + txt_name
                    with open(txt_path, 'w') as f_txt:
                        for item_index, item in enumerate(region_single_list):
                            f_txt.write("%s\n" % item) if item_index != dataDayNum - 1 else f_txt.write("%s" % item)

    print('Deta TXT Create finish')
    ProcessText = 80
    ProgressTracker.update_progress(ProcessText)

    # Delete
    _ = delete_directory(directory=os.path.join('UserData', nc_folder_name))
    _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned'))
    _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80'))
    _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det'))
    _ = delete_npy_file(file_path=os.path.join('UserData',
                                               feature_name_small + '_avg_array_80_' + input_SignName + '.npy'))
    if VMDLabel:
        _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_mode1'))
        _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_mode2'))
        _ = delete_directory(directory=os.path.join('UserData', nc_folder_name + '_turned_80_det' + '_VMD_mode3'))
    ProcessText = 90
    ProgressTracker.update_progress(ProcessText)

    # End
    ProcessText = 100
    ProgressTracker.update_progress(ProcessText)


if __name__ == '__main__':
    in_feature_name = ['SSD', 'SST']  # 用户输入要使用的特征名称(大写)
    in_nc = ["/home/ai03/ZYY/PyQt5UIv3/SSD20210101to20210121.nc",
             "/home/ai03/ZYY/PyQt5UIv3/SST20210101to20210121.nc"]  # 用户输入特征名称对应的nc文件
    in_SignName = ['28day', '21day']  # 用户输入的标记名称，用于区分不同的数据集
    PT = TaskProgress()
    for i in range(2):
        inFeature_name = in_feature_name[i]
        inNc = in_nc[i]
        inSignName = in_SignName[i]
        task_thread = threading.Thread(target=NcData_Process, args=(inFeature_name, inNc, inSignName, PT,))
        #monitor_thread = threading.Thread(target=monitor_progress, args=(PT,))
        task_thread.start()
        #monitor_thread.start()
        while True:
            time.sleep(1)
            # print(PT.get_progress())  # 显示处理进程
 #           if task_thread.is_alive() == False and monitor_thread.is_alive() == False:
 #               break
        # 等待所有线程完成
        task_thread.join()
  #      monitor_thread.join()
