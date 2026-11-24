import numpy as np
import os
import shutil


def output_region_generate(start_locate, end_locate):
    """
    生成0_0到9_9存在list里返回
    :param start_locate:
    :param end_locate:
    :return:
    """
    region_list = []
    for index1, row in enumerate(range(start_locate, end_locate)):
        for index2, column in enumerate(range(start_locate, end_locate)):
            location = str(row) + '_' + str(column)
            region_list.append(location)
    return region_list


def rotate_2d_array(array):
    # 按行进行逆序切片
    reversed_rows = array[::-1]
    # 按列进行逆序切片
    reversed_columns = [row[::-1] for row in reversed_rows]
    return reversed_columns


def mirror_2d_array(array):
    mirrored_array = [row[::-1] for row in array]
    return mirrored_array


def turn(data_list, save_dir):
    for index, data_dir in enumerate(data_list):
        # print(data_dir, index)
        data = np.array(np.load(data_dir))
        data = rotate_2d_array(data)
        data = mirror_2d_array(data)
        np.save(os.path.join(save_dir, f'array_{index + 1}.npy'), data)


def get_array_number(file_name):
    return int(file_name.split('_')[-1].split('.')[0])  # 以array后的序号作为排序关键字


def glob_dir_to_list(folder_dir):
    # 输入文件夹路径，将里面所有.np文件路径读取并存成list
    dir_list = []
    for root, dirs, files in os.walk(folder_dir):
        for file in files:
            dir_list.append(os.path.join(root, file))
    sorted_dir_list = sorted(dir_list, key=get_array_number)  # 使用自定义的排序规则,按照array的序号进行排序
    # print(sorted_dir_list)
    return sorted_dir_list


def delete_directory(directory):
    # 删除目录及文件
    if os.path.exists(directory):
        # 删除目录及其中所有内容
        shutil.rmtree(directory)
        print(f"成功删除目录 '{directory}' 及其中所有文件。")
        return f"成功删除目录 '{directory}' 及其中所有文件。"
    else:
        print(f"目录 '{directory}' 不存在。无需删除。")
        return f"目录 '{directory}' 不存在。无需删除。"


def delete_npy_file(file_path):
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"成功删除文件 '{file_path}'。")
        return f"成功删除文件 '{file_path}'。"
    else:
        print(f"文件 '{file_path}' 不存在。无需删除。")
        return f"文件 '{file_path}' 不存在。无需删除。"


def read_FitTxt_files(file_path):
    data_dict = {}
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if line.strip():  # 确保行不为空
                parts = line.split()
                if len(parts) >= 5:
                    region_id = parts[0]
                    a = float(parts[3].strip(','))
                    b = float(parts[6].strip(','))
                    c = float(parts[9])
                    data_dict[region_id] = {'a': a, 'b': b, 'c': c}

    return data_dict


def read_OceanNumTxt_files(file_path):
    data_dict = {}
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if line.strip():  # 确保行不为空
                parts = line.split()
                region_id = parts[0]
                oceannum = float(parts[1].strip(','))
                data_dict[region_id] = oceannum

    return data_dict


def read_EvaluationRecordTxt_files(file_path):
    data_list = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if line.strip():  # 确保行不为空
                parts = line.split()
                region_id = parts[0]
                data_list.append(region_id)

    return data_list


def MAE(y_pre, y):  # 平均绝对误差，对异常值不敏感，但它不能反映预测误差的分布情况
    # loss = np.sum(np.abs(y_pre - y)) / 3072
    loss = np.sum(np.abs(y_pre - y)) / 18
    return loss


# def init_args(args):
#     args.score_save_path = os.path.join(args.save_path, 'score.txt')
#     args.model_save_path = os.path.join(args.save_path, 'model')
#     args.pre_save_path = os.path.join(args.save_path, 'prediction')
#     os.makedirs(args.model_save_path, exist_ok=True)
#     os.makedirs(args.pre_save_path, exist_ok=True)
#     return args