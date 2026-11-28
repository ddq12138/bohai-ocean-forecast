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
    """
    时序建模骨干：num_layers 个 TransformerBlock + 展平。

    use_pos_encoding=True 时加入正弦位置编码（无参数，不改变 state_dict，
    因此仍可加载历史权重）。原实现缺少位置编码，24/48 个 token 的先后
    顺序信息完全丢失。
    """

    def __init__(self, input_dim, d_model, num_heads, num_layers, d_ff,
                 dropout=0.0, use_pos_encoding=False):
        super(Transformer, self).__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.use_pos_encoding = use_pos_encoding
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _sinusoidal_encoding(seq_len, d_model, device, dtype):
        """标准正弦位置编码，形状 (1, seq_len, d_model)，不含可学习参数。"""
        pe = torch.zeros(seq_len, d_model, device=device, dtype=dtype)
        position = torch.arange(0, seq_len, dtype=dtype, device=device).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=dtype, device=device)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        return pe.unsqueeze(0)

    def forward(self, x, mask=None):
        if self.use_pos_encoding:
            x = x + self._sinusoidal_encoding(x.size(1), x.size(2), x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, mask)
        x = x.view(-1, self.input_dim * self.d_model)
        return x


def calculate_trend_factors(tensor):
    """
    计算给定张量的趋势因子（衡量时间序列的加权走向）。

    原实现的问题：硬编码 steps=20（要求 T=21）、硬编码 `.cuda()`、
    用 Python for 循环逐列赋值。这里改为向量化实现，步长由输入实际
    时间维推导，设备跟随输入张量，数值结果与历史版本一致。

    参数:
    tensor (torch.Tensor): 形状为 (B, T, H, W) 的张量

    返回:
    torch.Tensor: 形状为 (B,) 的趋势因子
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Expected input to be a PyTorch tensor.")
    if tensor.dim() != 4:
        raise ValueError(f"期望 4 维张量 (B,T,H,W)，实际 {tuple(tensor.shape)}")

    means = tensor.mean(dim=(2, 3))                  # (B, T)
    diffs = means[:, 1:] - means[:, :-1]             # (B, T-1)

    steps = diffs.shape[1]
    if steps == 0:
        return torch.zeros(tensor.size(0), device=tensor.device, dtype=diffs.dtype)

    # 递减权重 A(1)…A(T-1)：exp(0) → exp(-5)
    weights = torch.exp(
        torch.linspace(0, -5, steps=steps, device=tensor.device, dtype=diffs.dtype)
    )
    coefficients = torch.where(diffs > 0, weights.unsqueeze(0), -weights.unsqueeze(0))
    return coefficients.sum(dim=1)


# 特征归一化使用的数据集下界/上界。
# 注意：原实现把常量写成了 min_val=4.11, max_val=-5.87，导致 min > max，
# 分母为负、归一化结果符号被翻转；这里按物理量程正确排序为 lo < hi。
FEATURE_LO = -5.87
FEATURE_HI = 4.11


def normalize_tensor(tensor, trend_factors, mode="legacy"):
    """
    根据趋势因子对五维张量进行归一化。

    参数:
    tensor (torch.Tensor): 形状为 (B, C, D, H, W) 的五维张量
    trend_factors (torch.Tensor): 形状为 (B,) 的趋势因子
    mode (str):
        "legacy" —— 保持历史行为（min/max 写反、两个分支在数学上完全等价）。
                    仅在加载历史训练权重时使用，保证推理数值与训练期一致。
        "fixed"  —— 修正版：常量按 lo<hi 正确排序，两个分支真正不同：
                    trend > 0  → 映射到 [0, 1]
                    trend <= 0 → 映射到 [-1, 0]

    返回:
    torch.Tensor: 归一化后的五维张量
    """
    if tensor.size(0) != trend_factors.size(0):
        raise ValueError(
            f"趋势因子维度 {trend_factors.size(0)} 与张量批次维 {tensor.size(0)} 不匹配"
        )

    if mode == "legacy":
        # 与历史实现逐元素等价：(x - 4.11) / (-5.87 - 4.11)
        return (tensor - 4.11) / (-5.87 - 4.11)

    if mode != "fixed":
        raise ValueError(f"未知的归一化模式: {mode!r}（应为 'legacy' 或 'fixed'）")

    span = FEATURE_HI - FEATURE_LO
    unit = (tensor - FEATURE_LO) / span                      # → [0, 1]
    neg = unit - 1.0                                          # → [-1, 0]
    trend = trend_factors.view(-1, *([1] * (tensor.dim() - 1)))
    return torch.where(trend > 0, unit, neg)




def modify_tensor(A, B):
    """
    用门控量 A 去调制特征 B（温盐交叉项对特征的加权）。

    原实现用 5 组布尔掩码逐分支赋值，且硬编码 `.cuda()`。化简后发现
    结果只取决于 B 的符号（A 的符号分支是死代码）：

        B > 0 ：C = B · (1 + A)
        B < 0 ：C = B · (1 − A)
        A = 0 ：C = B

    这里用等价的单行向量化实现，输出与历史版本逐元素相同，
    但不再绑定 CUDA，也不再产生 5 份中间布尔张量。
    """
    sign = torch.where(B > 0, 1.0, -1.0)
    return torch.where(A == 0, B, B * (1.0 + A * sign))



class STF_DFN(nn.Module):
    def __init__(self, region, mode="legacy", device=None):
        super(STF_DFN, self).__init__()

        self.region = region
        if mode not in ("legacy", "fixed"):
            raise ValueError(f"未知的模式: {mode!r}（应为 'legacy' 或 'fixed'）")
        # legacy：与历史训练权重完全兼容的前向语义
        # fixed ：修复版前向（激活输出头、去掉 Transformer 后的 ReLU、加位置编码）
        self.mode = mode
        self.device_ = torch.device(device) if device is not None else None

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
        self.transformer_d = Transformer(24, 16, 2, 6, 40, use_pos_encoding=self.mode == "fixed")
        self.transformer_t = Transformer(48, 16, 2, 6, 40, use_pos_encoding=self.mode == "fixed")
        self.transformer_s = Transformer(48, 16, 2, 6, 40, use_pos_encoding=self.mode == "fixed")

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

        # 均值场/掩膜等辅助张量改用「非持久化 buffer」：
        #   - persistent=False → 不写入 state_dict，历史权重仍可正常加载；
        #   - 注册为 buffer → 会随 model.to(device) 一起迁移，CPU/GPU 都可用。
        self.register_buffer("example", torch.zeros(1, 1, 1, 8, 8), persistent=False)

        # 均值场按「环境变量 → 主目录 → 备份目录」三级回退解析，
        # 避免主数据目录损坏时整个模型无法构造。
        ssd_path, ssd_src = resolve_dataset_path("dos", "step5_sliced/mean", f"{region}.npy")
        sst_path, sst_src = resolve_dataset_path("analysed_sst", "step5_sliced/mean", f"{region}.npy")
        sss_path, sss_src = resolve_dataset_path("sos", "step5_sliced/mean", f"{region}.npy")

        for _path, _src, _name in ((ssd_path, ssd_src, "密度"), (sst_path, sst_src, "温度"),
                                   (sss_path, sss_src, "盐度")):
            if _src == "missing":
                raise FileNotFoundError(f"区域 {region} 缺少{_name}均值文件: {_path}")
            if _src == "backup":
                print(f"[警告] 区域 {region} 的{_name}均值取自备份目录（时相可能与其它变量不一致）: {_path}")

        self.register_buffer(
            "average_array_ssd",
            torch.as_tensor(np.load(ssd_path), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "average_array_sst",
            torch.as_tensor(np.load(sst_path), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "average_array_sss",
            torch.as_tensor(np.load(sss_path), dtype=torch.float32),
            persistent=False,
        )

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
        land_mask_tensor = torch.as_tensor(land_mask, dtype=torch.float32)
        land_mask_tensor = land_mask_tensor.unsqueeze(dim=0).unsqueeze(dim=0)
        self.register_buffer("land_mask_tensor", land_mask_tensor, persistent=False)


    def _cross_term(self, x_temp, x_salt, tf_temp, tf_salt):
        """
        温盐交叉门控项 (S·|T| − T·|S|) / (|T|² + |S|²)。

        原实现分母没有 epsilon，当 T = S = 0 时会产生 NaN 并污染整条
        特征链（交叉项进入 cat 后会毒化后续所有层）。这里加 1e-8。
        """
        t_d = normalize_tensor(x_temp, tf_temp, mode=self.mode)
        s_d = normalize_tensor(x_salt, tf_salt, mode=self.mode)
        denom = torch.abs(t_d) ** 2 + torch.abs(s_d) ** 2 + 1e-8
        return (s_d * torch.abs(t_d) - t_d * torch.abs(s_d)) / denom

    def _post_transformer(self, x):
        """legacy：保留历史 ReLU；fixed：直接输出（ReLU 会丢弃一半零中心特征）。"""
        return torch.relu(x) if self.mode == "legacy" else x

    def _head(self, head, x):
        """
        回归头。legacy：8 层线性直接串联（数学上等价单层线性，历史权重即按此训练）。
        fixed：层间插入 GELU，使参数真正获得非线性表达能力。
        两种模式参数形状完全一致，state_dict 可互相加载。
        """
        if self.mode == "legacy":
            return head(x)
        last = len(head) - 1
        for i, layer in enumerate(head):
            x = layer(x)
            if i < last:
                x = torch.nn.functional.gelu(x)
        return x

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

        xf_1_bn = self._cross_term(x2_1, x3_1, trend_factors_sst, trend_factors_sss)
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

        xf_2_bn = self._cross_term(x2_2, x3_2, trend_factors_sst, trend_factors_sss)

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

        xf_3_bn = self._cross_term(x2_3, x3_3, trend_factors_sst, trend_factors_sss)

        x_cat_3 = torch.cat((modify_tensor(xf_3_bn, x1_3), modify_tensor(xf_3_bn, xf_3)), dim=1)
        x_cat_3 = self.Encoder6(x_cat_3)  # 64*24*16*1*1

        x_add_d = (x_cat_1 + x_cat_2 + x_cat_3) / 3
        x_add_d = x_add_d.squeeze().unsqueeze(0)
        x_trans_d = self.transformer_d(x_add_d) # 64*384
        x_trans_d = self._post_transformer(x_trans_d)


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
        x_trans_t = self._post_transformer(x_trans_t)
        x_trans_s = self.transformer_s(x_add_s) # 64*768
        x_trans_s = self._post_transformer(x_trans_s)

        xd = self._head(self.linear_d, x_trans_d)  # 64*7
        xt = self._head(self.linear_t, x_trans_t)  # 64*7
        xs = self._head(self.linear_s, x_trans_s)  # 64*7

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


# ---------------------------------------------------------------------------
# 数据目录解析（支持主目录损坏时的备份回退）
# ---------------------------------------------------------------------------
_DEFAULT_DATA_ROOT = "processed_data"

# 每个变量对应的目录级环境变量，便于显式指定
_ENV_ALIAS = {
    "analysed_sst": "BOHAI_SST_DIR",
    "sos": "BOHAI_SSS_DIR",
    "dos": "BOHAI_SSD_DIR",
}


def resolve_dataset_path(var_name, tail, filename):
    """
    解析 ``<变量目录>/<tail>/<filename>`` 的绝对路径。

    原实现把相对路径写死，一旦目录缺失或损坏就直接抛 FileNotFoundError。
    这里按优先级回退，并返回数据来源，便于调用方给出明确警告：

      1. ``env``     —— 环境变量（如 BOHAI_SST_DIR）显式指定的变量目录
      2. ``primary`` —— ``BOHAI_DATA_ROOT``（默认 processed_data）下的标准布局
      3. ``backup``  —— ``processed_data_*`` 备份目录（主目录损坏时的替代）

    返回:
        (path, source) —— path 一定存在；都不存在时返回首个候选与 "missing"。
    """
    import glob as _glob
    import os as _os

    roots = []
    alias = _ENV_ALIAS.get(var_name)
    if alias and _os.environ.get(alias):
        roots.append((_os.environ[alias], "env"))
    roots.append((_os.environ.get("BOHAI_DATA_ROOT", _DEFAULT_DATA_ROOT), "primary"))
    for d in sorted(_glob.glob("processed_data_*")):
        if _os.path.isdir(d):
            roots.append((d, "backup"))

    for root, source in roots:
        cand = _os.path.join(root, var_name, tail, filename)
        if _os.path.exists(cand):
            return cand, source

    first = _os.path.join(roots[0][0], var_name, tail, filename)
    return first, "missing"


class Model_DTS(nn.Module):
    """
    DTS 预报模型（海表密度 / 温度 / 盐度）。

    参数:
    region : 区域编号，如 "4_4"
    mode   : "legacy"（默认，兼容历史训练权重）或 "fixed"（修复版前向）
    device : None / "cpu" / "cuda" / torch.device。None 表示不主动迁移，
             由调用方决定；不再像原实现那样在构造函数里硬编码 .cuda()。
    """

    def __init__(self, region, mode="legacy", device=None):
        super(Model_DTS, self).__init__()
        self.model = STF_DFN(region, mode=mode, device=device)
        if device is not None:
            self.to(torch.device(device))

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

