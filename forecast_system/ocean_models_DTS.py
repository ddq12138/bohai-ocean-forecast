import torch
from torch import nn
import numpy as np
import math
from scipy.optimize import curve_fit

# 定义一次拟合函数
def linear_model(X, a, b, c):
    S, T = X
    return a * S + b * T + c

# 读取数据
def read_data(file_path):
    with open(file_path, 'r') as f:
        data = [float(line.strip()) for line in f.readlines()]
    return np.array(data)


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



class Transformer(nn.Module):
    def __init__(self, input_dim, d_model, num_heads, num_layers, d_ff, dropout=0.0):
        super(Transformer, self).__init__()
        self.input_dim = input_dim
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        x = x.view(-1, self.input_dim * 16)
        return x


def calculate_trend_factors(tensor):
    """
    计算给定张量的趋势因子。

    参数:
    tensor (torch.Tensor): 形状为 (64, 21, 8, 8) 的张量

    返回:
    torch.Tensor: 形状为 (64,) 的趋势因子
    """
    # 确保 tensor 是一个 PyTorch 张量
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Expected input to be a PyTorch tensor.")

    # 计算每个 8x8 区域的均值，结果是形状为 (64, 21)
    means = tensor.mean(dim=(2, 3))

    # 计算相邻均值的差值，结果是形状为 (64, 20)
    diffs = means[:, 1:] - means[:, :-1]

    # 生成递减的 A(i)，从 A(1) 到 A(20)
    A = torch.exp(torch.linspace(0, -5, steps=20)).cuda()  # 从 A(1) 到 A(20)

    # 初始化系数矩阵
    coefficients = torch.zeros_like(diffs).cuda()

    # 计算系数，使用 A(i) 或 -A(i) 基于差值的正负
    for i in range(20):
        coefficients[:, i] = torch.where(diffs[:, i] > 0, A[i], -A[i])

    # 计算趋势因子（对系数求和，结果是形状为 (64,)）
    trend_factors = torch.sum(coefficients, dim=1)

    return trend_factors


def normalize_tensor(tensor, trend_factors):
    """
    根据趋势因子对五维张量进行归一化。

    参数:
    tensor (torch.Tensor): 形状为 (64, C, D, H, W) 的五维张量
    trend_factors (torch.Tensor): 形状为 (64,) 的趋势因子

    返回:
    torch.Tensor: 归一化后的五维张量
    """
    # 确保趋势因子的维度与张量的批次维度匹配
    assert tensor.size(0) == trend_factors.size(0), "趋势因子的维度与张量的批次维度不匹配"

    # 创建一个输出张量
    normalized_tensor = torch.empty_like(tensor).cuda()

    # 对每个样本进行归一化处理
    for i in range(tensor.size(0)):
        # 获取当前样本的张量
        sample_tensor = tensor[i]

        # 计算当前样本的最小值和最大值
        # min_val = sample_tensor.min()
        # max_val = sample_tensor.max()
        min_val = torch.tensor(4.11)
        max_val = torch.tensor(-5.87)

        # 根据趋势因子的值选择归一化方法
        if trend_factors[i] > 0:
            # 0-1 归一化
            normalized_tensor[i] = (sample_tensor - min_val) / (max_val - min_val)
        else:
            # -1-0 归一化
            normalized_tensor[i] = ((sample_tensor - min_val) / (max_val - min_val))

    return normalized_tensor




def modify_tensor(A, B):
    # A和B必须是相同维度的五维张量
    A_pos = A > 0
    A_neg = A < 0
    A_zero = A == 0  # 新增：A中元素为0的条件
    B_pos = B > 0
    B_neg = B < 0

    # 创建一个与 B 形状相同的新张量 C
    C = B.clone().cuda()  # 注意检查是否为clone

    # 处理A > 0, B > 0
    C[A_pos & B_pos] = B[A_pos & B_pos] * (1 + A[A_pos & B_pos])

    # 处理A > 0, B < 0
    C[A_pos & B_neg] = B[A_pos & B_neg] * (1 - A[A_pos & B_neg])

    # 处理A < 0, B > 0
    C[A_neg & B_pos] = B[A_neg & B_pos] * (1 + A[A_neg & B_pos])

    # 处理A < 0, B < 0
    C[A_neg & B_neg] = B[A_neg & B_neg] * (1 - A[A_neg & B_neg])

    # 处理A == 0的情况，C元素直接等于B元素
    C[A_zero] = B[A_zero]

    return C



class STF_DFN(nn.Module):
    def __init__(self, region):
        super(STF_DFN, self).__init__()

        self.region = region

        # M1
        self.m1Encoder1 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 3*20*7*7
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 6*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 9*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*16*1*1
            nn.ReLU(True),
        )
        self.m1Encoder2 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 3*20*7*7
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 6*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 9*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*16*1*1
            nn.ReLU(True),
        )
        self.m1Encoder3 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 3*20*7*7
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 6*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 9*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*16*1*1
            nn.ReLU(True),
        )
        self.Encoder2 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 3*20*7*7
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 6*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 9*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*16*1*1
            nn.ReLU(True),
        )
        self.Encoder3 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=3, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 3*20*7*7
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=6, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 6*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=9, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 9*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=12, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*16*1*1
            nn.ReLU(True),
        )
        self.Encoder4 = nn.Sequential(
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=6, out_channels=12, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=12, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 18*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder5 = nn.Sequential(
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=12, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 18*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder6 = nn.Sequential(
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder7 = nn.Sequential(
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=12, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=12, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 18*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder8 = nn.Sequential(
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 18*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder9 = nn.Sequential(
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder10 = nn.Sequential(
            nn.AdaptiveAvgPool3d((20, 6, 6)),
            nn.Conv3d(in_channels=3, out_channels=12, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 12*19*5*5
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=12, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 18*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder11 = nn.Sequential(
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 18*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder12 = nn.Sequential(
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.transformer_d = Transformer(24, 16, 2, 6, 40)
        self.transformer_t = Transformer(48, 16, 2, 6, 40)
        self.transformer_s = Transformer(48, 16, 2, 6, 40)

        self.linear_d = nn.Sequential(
            nn.Linear(384, 350),
            nn.Linear(350, 300),
            nn.Linear(300, 250),
            nn.Linear(250, 200),
            nn.Linear(200, 150),
            nn.Linear(150, 100),
            nn.Linear(100, 50),
            nn.Linear(50, 7),
        )
        self.linear_t = nn.Sequential(
            nn.Linear(768, 576),
            nn.Linear(576, 384),
            nn.Linear(384, 192),
            nn.Linear(192, 96),
            nn.Linear(96, 48),
            nn.Linear(48, 24),
            nn.Linear(24, 12),
            nn.Linear(12, 7),
        )
        self.linear_s = nn.Sequential(
            nn.Linear(768, 576),
            nn.Linear(576, 384),
            nn.Linear(384, 192),
            nn.Linear(192, 96),
            nn.Linear(96, 48),
            nn.Linear(48, 24),
            nn.Linear(24, 12),
            nn.Linear(12, 7),
        )

        self.example = torch.randn(1, 1, 1, 8, 8)

        self.average_array_ssd = torch.FloatTensor(
            np.load(
                f'processed_data/dos/step5_sliced/mean/{region}.npy')).cuda()
        self.average_array_sst = torch.FloatTensor(
            np.load(
                f'processed_data/analysed_sst/step5_sliced/mean/{region}.npy')).cuda()
        self.average_array_sss = torch.FloatTensor(
            np.load(
                f'processed_data/sos/step5_sliced/mean/{region}.npy')).cuda()

        self.density_file = f'TXT_DTS/ssd_BOHAI_turned_det_min_sliced_8/{region}_SSD_A.txt'
        self.salinity_file = f'TXT_DTS/sss_BOHAI_turned_det_min_sliced_8/{region}_SSS_A.txt'
        self.temperature_file = f'TXT_DTS/sst_BOHAI_turned_det_min_sliced_8/{region}_SST_A.txt'

        # 读取数据
        D = read_data(self.density_file)
        S = read_data(self.salinity_file)
        T = read_data(self.temperature_file)

        # 拟合一次多项式
        initial_params_linear = [1.0, 1.0, 1.0]
        params_linear, _ = curve_fit(linear_model, (S, T), D, p0=initial_params_linear)

        # 拟合结果
        a, b, c = params_linear
        self.a = a
        self.b = b
        self.c = c

        land_mask = np.load(rf'land_mask/step5_sliced/{region}.npy')
        land_mask_tensor = torch.FloatTensor(land_mask).cuda()
        land_mask_tensor = land_mask_tensor.unsqueeze(dim=0).unsqueeze(dim=0)
        self.land_mask_tensor = land_mask_tensor


    def forward(self, f1m1, f1m2, f1m3, f2, f3):

        trend_factors_sst = calculate_trend_factors(f2)
        trend_factors_sss = calculate_trend_factors(f3)

        f1m1 = f1m1.unsqueeze(dim=1)  # ssd_mode1
        f1m2 = f1m2.unsqueeze(dim=1)  # ssd_mode2
        f1m3 = f1m3.unsqueeze(dim=1)  # ssd_mode3
        f2 = f2.unsqueeze(dim=1)  # sst
        f3 = f3.unsqueeze(dim=1)  # sss

        # SSD
        # 1
        x1_m1_1 = self.m1Encoder1[:2](f1m1)  # 64*3*20*7*7  # ssd_mode1
        x1_m2_1 = self.m1Encoder2[:2](f1m2)  # 64*3*20*7*7  # ssd_mode2
        x1_m3_1 = self.m1Encoder3[:2](f1m3)  # 64*3*20*7*7  # ssd_mode3
        x1_1 = x1_m1_1 + x1_m2_1 + x1_m3_1
        x2_1 = self.Encoder2[:2](f2)  # 64*3*20*7*7  # sst
        x3_1 = self.Encoder3[:2](f3)  # 64*3*20*7*7  # sss

        xf_1 = self.a * x3_1 + self.b * x2_1 + self.c

        x2_1_d = normalize_tensor(x2_1, trend_factors_sst)
        x3_1_d = normalize_tensor(x3_1, trend_factors_sss)
        xf_1_bn = (x3_1_d * torch.abs(x2_1_d) - x2_1_d * torch.abs(x3_1_d)) / (torch.abs(x2_1_d) ** 2 + torch.abs(x3_1_d) ** 2)
        x_cat_1 = torch.cat((modify_tensor(xf_1_bn, x1_1), modify_tensor(xf_1_bn, xf_1)), dim=1)
        x_cat_1 = self.Encoder4(x_cat_1)  # 64*24*16*1*1


        # 2
        x1_m1_2 = self.m1Encoder1[2:5](x1_m1_1)  # 64*6*19*5*5  # ssd_mode1
        x1_m2_2 = self.m1Encoder2[2:5](x1_m2_1)  # 64*6*19*5*5  # ssd_mode2
        x1_m3_2 = self.m1Encoder3[2:5](x1_m3_1)  # 64*6*19*5*5  # ssd_mode3
        x1_2 = x1_m1_2 + x1_m2_2 + x1_m3_2
        x2_2 = self.Encoder2[2:5](x2_1)  # 64*6*19*5*5  # sst
        x3_2 = self.Encoder3[2:5](x3_1)  # 64*6*19*5*5  # sss

        xf_2 = self.a * x3_2 + self.b * x2_2 + self.c

        x2_2_d = normalize_tensor(x2_2, trend_factors_sst)
        x3_2_d = normalize_tensor(x3_2, trend_factors_sss)

        xf_2_bn = (x3_2_d * torch.abs(x2_2_d) - x2_2_d * torch.abs(x3_2_d)) / (torch.abs(x2_2_d) ** 2 + torch.abs(x3_2_d) ** 2)

        x_cat_2 = torch.cat((modify_tensor(xf_2_bn, x1_2), modify_tensor(xf_2_bn, xf_2)), dim=1)
        x_cat_2 = self.Encoder5(x_cat_2)  # 64*24*16*1*1


        # 3
        x1_m1_3 = self.m1Encoder1[5:8](x1_m1_2)  # 64*9*18*3*3  # ssd_mode1
        x1_m2_3 = self.m1Encoder2[5:8](x1_m2_2)  # 64*9*18*3*3  # ssd_mode2
        x1_m3_3 = self.m1Encoder3[5:8](x1_m3_2)  # 64*9*18*3*3  # ssd_mode3
        x1_3 = x1_m1_3 + x1_m2_3 + x1_m3_3
        x2_3 = self.Encoder2[5:8](x2_2)  # 64*9*18*3*3  # sst
        x3_3 = self.Encoder3[5:8](x3_2)  # 64*9*18*3*3  # sss

        xf_3 = self.a * x3_3 + self.b * x2_3 + self.c

        x2_3_d = normalize_tensor(x2_3, trend_factors_sst)
        x3_3_d = normalize_tensor(x3_3, trend_factors_sss)

        xf_3_bn = (x3_3_d * torch.abs(x2_3_d) - x2_3_d * torch.abs(x3_3_d)) / (torch.abs(x2_3_d) ** 2 + torch.abs(x3_3_d) ** 2)

        x_cat_3 = torch.cat((modify_tensor(xf_3_bn, x1_3), modify_tensor(xf_3_bn, xf_3)), dim=1)
        x_cat_3 = self.Encoder6(x_cat_3)  # 64*24*16*1*1

        x_add_d = (x_cat_1 + x_cat_2 + x_cat_3) / 3
        x_add_d = x_add_d.squeeze().unsqueeze(0)
        x_trans_d = self.transformer_d(x_add_d) # 64*384
        x_trans_d = torch.relu(x_trans_d)


        # SST
        x2_1_t = self.Encoder7(x2_1)
        x2_2_t = self.Encoder8(x2_2)
        x2_3_t = self.Encoder9(x2_3)
        x_add_t1 = (x2_1_t + x2_2_t + x2_3_t) / 3
        x_add_t1 = x_add_t1.squeeze().unsqueeze(0)
        # SSS
        x2_1_s = self.Encoder10(x3_1)
        x2_2_s = self.Encoder11(x3_2)
        x2_3_s = self.Encoder12(x3_3)
        x_add_s1 = (x2_1_s + x2_2_s + x2_3_s) / 3
        x_add_s1 = x_add_s1.squeeze().unsqueeze(0)

        x_add_t2 = (x_add_d - self.a * x_add_s1 - self.c) / self.b
        x_add_t = torch.cat((x_add_t1, x_add_t2), dim=1)  # 64*48*16

        x_add_s2 = (x_add_d - self.b * x_add_t1 - self.c) / self.a
        x_add_s = torch.cat((x_add_s1, x_add_s2), dim=1)  # 64*48*16

        x_trans_t = self.transformer_t(x_add_t) # 64*768
        x_trans_t = torch.relu(x_trans_t)
        x_trans_s = self.transformer_s(x_add_s) # 64*768
        x_trans_s = torch.relu(x_trans_s)

        xd = self.linear_d(x_trans_d)  # 64*7
        xt = self.linear_t(x_trans_t)  # 64*7
        xs = self.linear_s(x_trans_s)  # 64*7

        list1 = []
        for i in range(xd.shape[1]):
            tensor_xd = ((xd[:, i]).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1)).expand_as(
                self.example)
            list1.append(tensor_xd)
        xd_expand = torch.cat(list1, dim=2)
        xd = xd_expand.squeeze(dim=1)
        xd = (xd + self.average_array_ssd.unsqueeze(dim=0).unsqueeze(dim=0).expand_as(xd)) * self.land_mask_tensor

        list2 = []
        for i in range(xt.shape[1]):
            tensor_xt = ((xt[:, i]).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1)).expand_as(
                self.example)
            list2.append(tensor_xt)
        xt_expand = torch.cat(list2, dim=2)
        xt = xt_expand.squeeze(dim=1)
        xt = (xt + self.average_array_sst.unsqueeze(dim=0).unsqueeze(dim=0).expand_as(xt)) * self.land_mask_tensor

        list3 = []
        for i in range(xs.shape[1]):
            tensor_xs = ((xs[:, i]).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1)).expand_as(
                self.example)
            list3.append(tensor_xs)
        xs_expand = torch.cat(list3, dim=2)
        xs = xs_expand.squeeze(dim=1)
        xs = (xs + self.average_array_sss.unsqueeze(dim=0).unsqueeze(dim=0).expand_as(xs)) * self.land_mask_tensor

        return xd, xt, xs


class Model_DTS(nn.Module):
    def __init__(self, region):
        super(Model_DTS, self).__init__()
        self.model = STF_DFN(region).cuda()

    def forward(self, x1_1, x1_2, x1_3, x2, x3):
        xd, xt, xs = self.model(x1_1, x1_2, x1_3, x2, x3)
        return xd, xt, xs

# x1_1 = torch.randn(1, 21, 8, 8).cuda()
# x1_2 = torch.randn(1, 21, 8, 8).cuda()
# x1_3 = torch.randn(1, 21, 8, 8).cuda()
# x2 = torch.randn(1, 21, 8, 8).cuda()
# x3 = torch.randn(1, 21, 8, 8).cuda()
#
# model = Model('0_9')
# xd, xt, xs = model(x1_1, x1_2, x1_3, x2 ,x3)
# print(xd.shape, xt.shape, xs.shape)

