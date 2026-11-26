import time
import glob
import math
import numpy as np
import torch
import sys
import argparse
from tqdm import tqdm
from torch.utils.data import Dataset
from torch import nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import os


class EvaluateDataset_Developer(Dataset):
    """
    开发者Dataset，输入要给21+64+7-1=91天的数据, 便于验证
    """
    def __init__(self, train_F1mode1, train_F1mode2, train_F1mode3, train_F2, train_F3):
        # train_F1mode1_det
        # print(train_F1mode1)
        self.data_list1_1 = []
        lines_m0 = (open(train_F1mode1).read().splitlines())[0:84]
        # print('lines_m0', lines_m0)
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[0]
            # print(file_name1)
            self.data_list1_1.append(file_name1)
        # print('self.data_list1_1', self.data_list1_1)
        # train_F1mode2_det
        self.data_list1_2 = []
        lines_m0 = (open(train_F1mode2).read().splitlines())[0:84]
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[0]
            self.data_list1_2.append(file_name1)
        # train_F1mode3_det
        self.data_list1_3 = []
        lines_m0 = (open(train_F1mode3).read().splitlines())[0:84]
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[0]
            self.data_list1_3.append(file_name1)
        # train_F2_det
        self.data_listf2_1 = []
        lines_m0 = (open(train_F2).read().splitlines())[0:84]
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[0]
            self.data_listf2_1.append(file_name1)
        # train_F3_det
        self.data_listf3_1 = []
        lines_m0 = (open(train_F3).read().splitlines())[0:84]
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[0]
            self.data_listf3_1.append(file_name1)
        # # train_F1  # 真值
        # self.data_list7 = []
        # print(train_F1)
        # lines_l0 = (open(train_F1).read().splitlines())[0:91]
        # print(lines_l0)
        # for index, line in enumerate(lines_l0):
        #     file_name2 = line.split()[0]
        #     self.data_list7.append(file_name2)
        # print('self.data_list7', self.data_list7)

    def __getitem__(self, index_m):
        # F1mode1
        day_list1_1 = []
        for day in range(0, 21):
            day_list1_1.append(np.expand_dims(np.load(self.data_list1_1[day]), axis=0))
        merged_array_1_1 = np.concatenate(day_list1_1)
        # F1mode2
        day_list1_2 = []
        for day in range(0, 21):
            day_list1_2.append(np.expand_dims(np.load(self.data_list1_2[day]), axis=0))
        merged_array_1_2 = np.concatenate(day_list1_2)
        # F1mode3
        day_list1_3 = []
        for day in range(0, 21):
            day_list1_3.append(np.expand_dims(np.load(self.data_list1_3[day]), axis=0))
        merged_array_1_3 = np.concatenate(day_list1_3)
        # F2
        day_list2 = []
        for day in range(0, 21):
            day_list2.append(np.expand_dims(np.load(self.data_listf2_1[day]), axis=0))
        merged_array_2 = np.concatenate(day_list2)
        # F3
        day_list3 = []
        for day in range(0, 21):
            day_list3.append(np.expand_dims(np.load(self.data_listf3_1[day]), axis=0))
        merged_array_3 = np.concatenate(day_list3)
        # # F1  # 真值
        # day_list7_1 = []
        # for day in range(0, 7):
        #     day_list7_1.append(np.expand_dims(np.load(self.data_list7[day + 21]), axis=0))
        # merged_array_7 = np.concatenate(day_list7_1)

        return torch.FloatTensor(merged_array_1_1), torch.FloatTensor(merged_array_1_2), torch.FloatTensor(
            merged_array_1_3), torch.FloatTensor(
            merged_array_2), torch.FloatTensor(merged_array_3)

    def __len__(self):
        return len(self.data_listf3_1)


class EvaluateDataset_User(Dataset):
    """
    用户端Dataset， 输入要给21天的数据
    """

    def __init__(self, train_F1mode1, train_F1mode2, train_F1mode3, train_F2, train_F3):
        # train_F1mode1_det
        self.data_list1_1 = []
        lines_m0 = (open(train_F1mode1[1]).read().splitlines())
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[1]
            self.data_list1_1.append(file_name1)
        # train_F1mode2_det
        self.data_list1_2 = []
        lines_m0 = (open(train_F1mode2[1]).read().splitlines())
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[1]
            self.data_list1_2.append(file_name1)
        # train_F1mode3_det
        self.data_list1_3 = []
        lines_m0 = (open(train_F1mode3[1]).read().splitlines())
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[1]
            self.data_list1_3.append(file_name1)
        # train_F2_det
        self.data_listf2_1 = []
        lines_m0 = (open(train_F2[1]).read().splitlines())
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[1]
            self.data_listf2_1.append(file_name1)
        # train_F3_det
        self.data_listf3_1 = []
        lines_m0 = (open(train_F3[1]).read().splitlines())
        for index, line in enumerate(lines_m0):
            file_name1 = line.split()[1]
            self.data_listf3_1.append(file_name1)

    def __getitem__(self, index_m):
        # F1mode1
        day_list1_1 = []
        for day in range(0, 21):
            day_list1_1.append(np.expand_dims(np.load(self.data_list1_1[day]), axis=0))
        merged_array_1_1 = np.concatenate(day_list1_1)
        # F1mode2
        day_list1_2 = []
        for day in range(0, 21):
            day_list1_2.append(np.expand_dims(np.load(self.data_list1_2[day]), axis=0))
        merged_array_1_2 = np.concatenate(day_list1_2)
        # F1mode3
        day_list1_3 = []
        for day in range(0, 21):
            day_list1_3.append(np.expand_dims(np.load(self.data_list1_3[day]), axis=0))
        merged_array_1_3 = np.concatenate(day_list1_3)
        # F2
        day_list2 = []
        for day in range(0, 21):
            day_list2.append(np.expand_dims(np.load(self.data_listf2_1[day]), axis=0))
        merged_array_2 = np.concatenate(day_list2)
        # F3
        day_list3 = []
        for day in range(0, 21):
            day_list3.append(np.expand_dims(np.load(self.data_listf3_1[day]), axis=0))
        merged_array_3 = np.concatenate(day_list3)

        return torch.FloatTensor(merged_array_1_1), torch.FloatTensor(merged_array_1_2), torch.FloatTensor(
            merged_array_1_3), torch.FloatTensor(
            merged_array_2), torch.FloatTensor(merged_array_3)

    def __len__(self):
        return len(self.data_list7)


class Evaluation(nn.Module):
    """
    计算评价指标 MAE, RMSE, MRE, PACC
    """

    def __init__(self):
        super(Evaluation, self).__init__()
        self.abs = torch.abs  # 绝对值
        self.sum = torch.sum  # 求和
        self.sqrt = torch.sqrt  # 开根号
        self.square = torch.square  # 平方

    def Parts_Cal(self, y_pre, landnum):  # 计算有效海域像素数目
        parts = (y_pre.shape[0] * y_pre.shape[1] * (y_pre.shape[2] * y_pre.shape[3] - landnum))
        return parts

    def MAE(self, y_pre, y):  # 平均绝对误差，对异常值不敏感，但它不能反映预测误差的分布情况
        loss = self.sum(self.abs(y_pre - y))
        return loss

    def MSE(self, y_pre, y):  # 均方误差，对异常值敏感，但能够反映预测误差的分布情况
        loss = self.sum(self.square(self.abs(y_pre - y)))
        return loss

    def RMSE(self, MSE):  # 均方根误差，对异常值敏感，但能够反映预测误差的分布情况
        loss = self.sqrt(MSE)
        return loss

    def MRE(self, y_pre, y):  # 平均相对误差，反映相对误差的大小，但是不能反映绝对误差的大小
        loss = self.sum(self.abs(y - y_pre) / (self.abs(y) + 1e-6))
        return loss

    def forward(self, y_pre, y, Landnum):
        Parts = self.Parts_Cal(y_pre, Landnum)
        MAE = self.MAE(y_pre, y) / Parts  # 单位kg/m3
        MSE = self.MSE(y_pre, y) / Parts  # 单位kg/m3
        RMSE = self.RMSE(MSE)  # 单位kg/m3
        MRE = self.MRE(y_pre, y) / Parts  # 单位%
        PACC = 1 - MRE  # 预测精度，单位%，越高越好
        # print(Parts)
        return MAE, RMSE, MRE, PACC


class Evaluation_Picture(nn.Module):
    """
    计算评价指标 MAE, RMSE, MRE, PACC
    """

    def __init__(self):
        super(Evaluation_Picture, self).__init__()
        self.abs = torch.abs  # 绝对值
        self.sum = torch.sum  # 求和
        self.sqrt = torch.sqrt  # 开根号
        self.square = torch.square  # 平方

    def MAE(self, y_pre, y):  # 平均绝对误差，对异常值不敏感，但它不能反映预测误差的分布情况
        loss_picture = self.abs(y_pre - y)
        return loss_picture

    def RMSE(self, y_pre, y):  # 均方根误差，对异常值敏感，但能够反映预测误差的分布情况
        loss_picture = self.sqrt(self.square(self.abs(y_pre - y)))
        return loss_picture

    def MRE(self, y_pre, y):  # 平均相对误差，反映相对误差的大小，但是不能反映绝对误差的大小
        loss_picture = self.abs(y - y_pre) / (self.abs(y) + 1e-6)
        return loss_picture

    def forward(self, y_pre, y):
        MAE_picture = self.MAE(y_pre, y)  # 单位kg/m3
        RMSE_picture = self.RMSE(y_pre, y)  # 单位kg/m3
        MRE_picture = self.MRE(y_pre, y)  # 单位%
        return MAE_picture, RMSE_picture, MRE_picture


class Transformer(nn.Module):
    def __init__(self, input_dim, d_model, num_heads, num_layers, d_ff, dropout=0.0):
        super(Transformer, self).__init__()
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        x = x.view(-1, 24 * 16)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        bs = q.size(0)
        q = self.q_linear(q).view(bs, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_linear(k).view(bs, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_linear(v).view(bs, -1, self.num_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        output = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bs, -1, self.d_model)
        return self.out(output)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.0):
        super(TransformerBlock, self).__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output = self.attention(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        ff_output = self.feed_forward(x)
        return self.norm2(x + self.dropout2(ff_output))


class CONV3D_LSTM(nn.Module):
    def __init__(self, pre_feature_location_avg_npy_input, land_mask_npy_input, a_input, b_input, c_input):
        super(CONV3D_LSTM, self).__init__()
        self.m1Encoder1 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.m1Encoder2 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.m1Encoder3 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.Encoder2 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.Encoder3 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.Encoder4 = nn.Sequential(
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=6, out_channels=12, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=12, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.Encoder5 = nn.Sequential(
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=12, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.Encoder6 = nn.Sequential(
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            nn.ReLU(True),
        )
        self.transformer = Transformer(24, 16, 2, 6, 40)

        self.linear = nn.Sequential(
            nn.Linear(384, 350),
            nn.Linear(350, 300),
            nn.Linear(300, 250),
            nn.Linear(250, 200),
            nn.Linear(200, 150),
            nn.Linear(150, 100),
            nn.Linear(100, 50),
            nn.Linear(50, 7),
        )
        self.example = torch.randn(1, 1, 1, 8, 8)
        self.average_array = pre_feature_location_avg_npy_input
        self.landmask = land_mask_npy_input.unsqueeze(dim=0).unsqueeze(dim=0)
        self.a = a_input
        self.b = b_input
        self.c = c_input

    def forward(self, f1m1, f1m2, f1m3, f2, f3):
        f1m1 = f1m1.unsqueeze(dim=1)  # ssd_mode1  # 1*1*21*8*8
        f1m2 = f1m2.unsqueeze(dim=1)  # ssd_mode2
        f1m3 = f1m3.unsqueeze(dim=1)  # ssd_mode3
        f2 = f2.unsqueeze(dim=1)  # sst
        f3 = f3.unsqueeze(dim=1)  # sss
        # print(f1m1.shape, f1m2.shape, f1m3.shape, f2.shape, f3.shape)

        # 1
        x1_m1_1 = self.m1Encoder1[:2](f1m1)  # 1*3*20*7*7  # ssd_mode1
        x1_m2_1 = self.m1Encoder2[:2](f1m2)  # 1*3*20*7*7  # ssd_mode2
        x1_m3_1 = self.m1Encoder3[:2](f1m3)  # 1*3*20*7*7  # ssd_mode3
        x1_1 = x1_m1_1 + x1_m2_1 + x1_m3_1
        x2_1 = self.Encoder2[:2](f2)  # 1*3*20*7*7  # sst
        x3_1 = self.Encoder3[:2](f3)  # 1*3*20*7*7  # sss
        xf_1 = self.a * x3_1 + self.b * x2_1 + self.c
        # print(x1_1.shape, xf_1.shape)
        x_cat_1 = torch.cat((x1_1, xf_1), dim=1)
        x_cat_1 = self.Encoder4(x_cat_1)  # 1*24*16*1*1
        # 2
        x1_m1_2 = self.m1Encoder1[2:5](x1_m1_1)  # 1*6*19*5*5  # ssd_mode1
        x1_m2_2 = self.m1Encoder2[2:5](x1_m2_1)  # 1*6*19*5*5  # ssd_mode2
        x1_m3_2 = self.m1Encoder3[2:5](x1_m3_1)  # 1*6*19*5*5  # ssd_mode3
        x1_2 = x1_m1_2 + x1_m2_2 + x1_m3_2
        x2_2 = self.Encoder2[2:5](x2_1)  # 1*6*19*5*5  # sst
        x3_2 = self.Encoder3[2:5](x3_1)  # 1*6*19*5*5  # sss
        xf_2 = self.a * x3_2 + self.b * x2_2 + self.c
        x_cat_2 = torch.cat((x1_2, xf_2), dim=1)
        x_cat_2 = self.Encoder5(x_cat_2)  # 1*24*16*1*1
        # 3
        x1_m1_3 = self.m1Encoder1[5:8](x1_m1_2)  # 1*9*18*3*3  # ssd_mode1
        x1_m2_3 = self.m1Encoder2[5:8](x1_m2_2)  # 1*9*18*3*3  # ssd_mode2
        x1_m3_3 = self.m1Encoder3[5:8](x1_m3_2)  # 1*9*18*3*3  # ssd_mode3
        x1_3 = x1_m1_3 + x1_m2_3 + x1_m3_3
        x2_3 = self.Encoder2[5:8](x2_2)  # 1*9*18*3*3  # sst
        x3_3 = self.Encoder3[5:8](x3_2)  # 1*9*18*3*3  # sss
        xf_3 = self.a * x3_3 + self.b * x2_3 + self.c
        x_cat_3 = torch.cat((x1_3, xf_3), dim=1)
        x_cat_3 = self.Encoder6(x_cat_3)  # 1*24*16*1*1
        # ADD
        x_add = (x_cat_1 + x_cat_2 + x_cat_3) / 3
        x_add = x_add.squeeze(dim=3)
        x_add = x_add.squeeze(dim=3)
        x_trans = self.transformer(x_add)  # 1*384
        x_gru = torch.relu(x_trans)
        x5 = self.linear(x_gru)  # 1*7

        list1 = []
        for i in range(x5.shape[1]):
            tensor_x5 = ((x5[:, i]).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1)).expand_as(
                self.example)
            list1.append(tensor_x5)
        x5_expand = torch.cat(list1, dim=2)
        x6 = x5_expand.squeeze(dim=1)  # 1*7*8*8
        x7 = (x6 + self.average_array.unsqueeze(dim=0).unsqueeze(dim=0).expand_as(x6)) * self.landmask
        return x7


class Model(nn.Module):
    def __init__(self, predict_feature_location_avg, land_mask, a, b, c):
        super(Model, self).__init__()
        self.landnum = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = CONV3D_LSTM(pre_feature_location_avg_npy_input=predict_feature_location_avg,
                                 land_mask_npy_input=land_mask,
                                 a_input=a,
                                 b_input=b,
                                 c_input=c).to(self.device)
        self.loss = Evaluation()
        self.opt = torch.optim.Adam(self.parameters(), lr=0.0001, weight_decay=1e-6)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=5, gamma=0.95)

    def forward(self, x1_1, x1_2, x1_3, x2, x3):
        x = self.model(x1_1, x1_2, x1_3, x2, x3)
        return x

    def eval_network(self, test_dl, Landnum):
        self.landnum = Landnum
        self.eval()
        tqdm.write("Evaluating................")
        total_loss1, total_loss2, total_loss3, num = 0, 0, 0, 0
        list1 = []
        with torch.no_grad():
            for num, (detf1m1, detf1m2, detf1m3, detf2, detf3) in tqdm(enumerate(test_dl, start=1),
                                                                             total=len(test_dl), file=sys.stdout):
                detf1m1, detf1m2, detf1m3, detf2, detf3 = detf1m1.to(self.device), detf1m2.to(self.device), detf1m3.to(
                    self.device), detf2.to(self.device), detf3.to(self.device)
                # print(detf1m1.shape)
                y_pre_7 = self.model.forward(detf1m1, detf1m2, detf1m3, detf2, detf3)
                # MAE, RMSE, MRE, PACC = self.loss.forward(y_pre_7, f1_7, Landnum=self.landnum)
                y_pre_np = (y_pre_7.cpu())
                y_pre_np = np.array(y_pre_np)
                list1.append(y_pre_np)
                # total_loss1 += MAE
                # total_loss2 += RMSE
                # total_loss3 += MRE
            merged_array = np.concatenate(list1, axis=0)
            return total_loss1 / num, total_loss2 / num, total_loss3 / num, merged_array

    def load_parameters(self, path):
        self_state = self.state_dict()
        loaded_state = torch.load(path)
        for name, param in loaded_state.items():
            origin_name = name
            if name not in self_state:
                name = name.replace("module.", "")
                if name not in self_state:
                    tqdm.write("%s is not in the model." % origin_name)
                    continue
            if self_state[name].size() != loaded_state[origin_name].size():
                tqdm.write("Wrong parameter length: %s, model: %s, loaded: %s" % (
                    origin_name, self_state[name].size(), loaded_state[origin_name].size()))
                continue
            self_state[name].copy_(param)
    # def load_parameters(self, path):
    #     # print(path)
    #     # print(torch.load(path).keys())
    #     self.load_state_dict(torch.load(path))


def process_and_save_tensor(tensor, save_dir):
    # 确保保存路径存在，如果不存在则创建
    os.makedirs(save_dir, exist_ok=True)

    # 将张量切片为 7 个 80x80 的数组并保存
    for i in range(tensor.shape[0]):
        array_slice = tensor[i]
        # 保存数组为 npy 文件
        np.save(os.path.join(save_dir, f"array_{i + 1}.npy"), array_slice)

        # 可视化数组
        plt.figure(figsize=(4, 4))
        plt.imshow(array_slice, cmap='jet', norm=LogNorm())
        plt.colorbar()
        plt.title(f"Array {i + 1}")
        plt.savefig(os.path.join(save_dir, f"array_{i + 1}.png"))  # 保存可视化图像
        plt.close()

        print(f"Array {i + 1} saved and visualized.")

    print("All arrays saved and visualized successfully.")


if __name__ == '__main__':
    a = 1.2442683603329012
    b = -0.16594267384708172
    c = 6.751164072227311e-10
    landnum = 64
    x1 = torch.randn(1, 21, 8, 8).cuda()
    x2 = torch.randn(1, 21, 8, 8).cuda()
    x3 = torch.randn(1, 21, 8, 8).cuda()
    x4 = torch.randn(1, 21, 8, 8).cuda()
    x5 = torch.randn(1, 21, 8, 8).cuda()
    y = torch.randn(1, 7, 8, 8).cuda()
    predict_feature_location_avg = torch.randn(8, 8).cuda()
    land_mask = torch.randn(1, 7, 8, 8).cuda()
    model = Model(predict_feature_location_avg=predict_feature_location_avg, land_mask=land_mask)
    evaluation = Evaluation()
    evaluation_picture = Evaluation_Picture()
    y_pre = model(x1, x2, x3, x4, x5)
    print(y_pre.shape, y.shape)
    MAE, RMSE, MRE, PACC = evaluation(y_pre, y, 0)
    MAE_picture, RMSE_picture, MRE_picture = evaluation_picture(y_pre, y)
    y_pre, MAE_picture, RMSE_picture, MRE_picture = y_pre.squeeze(), MAE_picture.squeeze(), RMSE_picture.squeeze(), MRE_picture.squeeze()
