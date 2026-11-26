import torch
from torch import nn
import numpy as np
import math
from scipy.optimize import curve_fit


class SpatialAttention3D(nn.Module):
    """三维时空空间注意力模块"""
    def __init__(self, kernel_size=3):
        super().__init__()
        assert kernel_size in (3, 7), "核尺寸需为3或7"
        padding = 3 if kernel_size == 7 else 1
        
        # 时空特征压缩层（时间维平均+通道维聚合）
        self.conv = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=(1, kernel_size, kernel_size), 
                      padding=(0, padding, padding), bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x形状: [B, C, T, H, W]
        # 跨通道聚合（空间显著性增强）
        avg_pool = torch.mean(x, dim=1, keepdim=True)  # [B,1,T,H,W]
        max_pool, _ = torch.max(x, dim=1, keepdim=True)  # [B,1,T,H,W]
        concat = torch.cat([avg_pool, max_pool], dim=1)  # [B,2,T,H,W]
        
        # 生成空间注意力权重
        att_map = self.conv(concat)  # [B,1,T,H,W]
        return att_map  # 空间重加权

class SpatioTemporalAttention(nn.Module):
    """联合时空注意力（通道+空间+时序）"""
    def __init__(self, in_channels, reduction_channels):
        super().__init__()
        # 通道注意力（压缩时间维）
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool3d((None, 1, 1)),  # [B,C,T,1,1]
            nn.Conv3d(in_channels, reduction_channels, kernel_size=1),
            nn.ReLU(),
            nn.Conv3d(reduction_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_att = SpatialAttention3D()

    def forward(self, x):
        channel_map = self.channel_att(x)  # 通道权重 [B,C,T,1,1]
        x_channel = x * channel_map
        
        spatial_map = self.spatial_att(x_channel)  # 空间权重 [B,1,T,H,W]
        return channel_map * spatial_map

class aggregate_atm(nn.Module):
    """
    双流注意力门控融合。

    修复点（mode="fixed"）：原实现两路回连都取 `x[:, :c_in]`，导致第二路
    x2 的更新量实际来自第一路的卷积输出，双流融合退化为单流。修正后第二路
    取 `x[:, c_in:2*c_in]`。mode="legacy" 保留历史行为以兼容旧权重。
    """

    def __init__(self, in_channels, reduction_channels, mode="legacy"):
        super().__init__()
        self.mode = mode
        self.atm = SpatioTemporalAttention(in_channels * 2, reduction_channels * 2)
        self.conv = nn.Conv3d(in_channels * 2, in_channels, kernel_size=1)

    def forward(self, x1, x2):
        c_in = x1.size(1)
        max_1 = torch.abs(x1).max()
        max_2 = torch.abs(x2).max()
        x1_0 = x1
        x2_0 = x2
        x1 = x1 / (max_1 + 1e-10)
        x2 = x2 / (max_2 + 1e-10)
        x = torch.cat((x1, x2), 1)
        x = self.conv(x + self.atm(x) * x)
        x1_g = x[:, :c_in] / 2 * max_1
        if self.mode == "fixed":
            x2_g = x[:, c_in:2 * c_in] / 2 * max_2
        else:
            x2_g = x[:, :c_in] / 2 * max_2
        x1 = (x1_0 + x1_g) / 2
        x2 = (x2_0 + x2_g) / 2
        return x1, x2

class aggregate_3atm(nn.Module):
    """三流注意力门控融合（当前未被 STF_DFN 使用，保留以便实验）。"""

    def __init__(self, in_channels, reduction_channels, mode="legacy"):
        super().__init__()
        self.mode = mode
        self.atm = SpatioTemporalAttention(in_channels * 3, reduction_channels * 3)
        self.conv = nn.Conv3d(in_channels * 3, in_channels, kernel_size=1)

    def forward(self, x1, x2, x3):
        c_in = x1.size(1)
        max_1 = torch.abs(x1).max()
        max_2 = torch.abs(x2).max()
        max_3 = torch.abs(x3).max()
        x1_0 = x1
        x2_0 = x2
        x3_0 = x3
        x1 = x1 / (max_1 + 1e-10)
        x2 = x2 / (max_2 + 1e-10)
        x3 = x3 / (max_3 + 1e-10)
        x = torch.cat((x1, x2, x3), 1)
        x = self.conv(x + self.atm(x) * x)
        x1_g = x[:, :c_in] / 2 * max_1
        if self.mode == "fixed":
            x2_g = x[:, c_in:2 * c_in] / 2 * max_2
            x3_g = x[:, 2 * c_in:3 * c_in] / 2 * max_3
        else:
            x2_g = x[:, :c_in] / 2 * max_2
            x3_g = x[:, :c_in] / 2 * max_3
        x1 = (x1_0 + x1_g) / 2
        x2 = (x2_0 + x2_g) / 2
        x3 = (x3_0 + x3_g) / 2
        return x1, x2, x3


class ConvLSTMFusion(nn.Module):
    def __init__(self, in_channels=6, hidden_channels=3, kernel_size=(3, 3)):
        super().__init__()
        
        # 使用ConvLSTM直接进行时空融合
        self.convlstm = ConvLSTMCell(
            input_dim=in_channels,
            hidden_dim=hidden_channels,
            kernel_size=kernel_size
        )
        
    def forward(self, x1, x2):
        c_in = x1.size(1)
        # print("input size:", x1.size(), x2.size())
        max_1 = torch.abs(x1).max()
        max_2 = torch.abs(x2).max()
        x1_0 = x1
        x2_0 = x2
        x1 = x1 / (max_1 + 1e-10)
        x2 = x2 / (max_2 + 1e-10)
        # 融合双流输入 [64, 3, 20, 7, 7] -> [64, 6, 20, 7, 7]
        fused = torch.cat((x1, x2), dim=1)
        
        # 调整维度顺序: [batch, channels, time, H, W] -> [time, batch, channels, H, W]
        fused = fused.permute(2, 0, 1, 3, 4)  # 现在 [20, 64, 6, 7, 7]
        
        # 初始化隐藏状态
        # print('fused.size :', fused.size())
        # b, _, _, h, w = fused.size(1), *fused.size()[3:]
        b, h, w = fused.size(1), fused.size(3), fused.size(4)
        h_t, c_t = self.convlstm.init_hidden(b, (h, w))
        h_t, c_t = h_t.to(fused.device), c_t.to(fused.device)
        
        # 处理每个时间步
        output_sequence = []
        for t in range(fused.size(0)):
            h_t, c_t = self.convlstm(fused[t], (h_t, c_t))
            output_sequence.append(h_t)
        
        # 转换回原始维度 [time, batch, channels, H, W] -> [batch, channels, time, H, W]
        output = torch.stack(output_sequence, dim=0).permute(1, 2, 0, 3, 4)
        x1_g = output[:, :c_in] / 2 * max_1
        x2_g = output[:, :c_in] / 2 * max_2
        x1 = (x1_0 + x1_g) / 2
        x2 = (x2_0 + x2_g) / 2
        
        return x1, x2

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias=True):
        super().__init__()
        self.padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        
        # 门控卷积层
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,  # 对应i,f,o,g四个门
            kernel_size=kernel_size,
            padding=self.padding,
            bias=bias
        )
        
        self.hidden_dim = hidden_dim
    
    def forward(self, x, cur_state):
        h_cur, c_cur = cur_state
        
        # 拼接当前输入和前一时间步的隐藏状态
        combined = torch.cat([x, h_cur], dim=1)
        
        # 门控计算
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        # 更新细胞状态
        c_next = f * c_cur + i * g
        # 更新隐藏状态
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_dim, height, width),
            torch.zeros(batch_size, self.hidden_dim, height, width)
        )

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
    def __init__(self, d_model, d_ff, dropout=0):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        # self.gelu = nn.GELU()
        ### replace relu to gelu, add drop out?

    def forward(self, x):
        # return self.linear2(self.dropout(self.gelu(self.linear1(x))))
        return self.linear2(torch.relu(self.linear1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0):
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
    时序建模骨干。use_pos_encoding=True 时加入正弦位置编码（无参数，
    不改变 state_dict，历史权重仍可加载）。
    """

    def __init__(self, input_dim, d_model, num_heads, num_layers, d_ff,
                 dropout=0, use_pos_encoding=False):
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


class STF_DFN(nn.Module):
    def __init__(self, region, mode="legacy", device=None):
        super(STF_DFN, self).__init__()

        self.region = region
        if mode not in ("legacy", "fixed"):
            raise ValueError(f"未知的模式: {mode!r}（应为 'legacy' 或 'fixed'）")
        self.mode = mode
        self.device_ = torch.device(device) if device is not None else None

        self.Encoder1 = nn.Sequential(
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
        self.Encoder5 = nn.Sequential(
            nn.AdaptiveAvgPool3d((19, 4, 4)),
            nn.Conv3d(in_channels=6, out_channels=18, kernel_size=(2, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 18*18*3*3
            nn.ReLU(True),
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=18, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
            # 24*16*1*1
            nn.ReLU(True),
        )
        self.Encoder6 = nn.Sequential(
            nn.AdaptiveAvgPool3d((18, 2, 2)),
            nn.Conv3d(in_channels=9, out_channels=24, kernel_size=(3, 2, 2), stride=(1, 1, 1), padding=(0, 0, 0)),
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

        self.transformer_c = Transformer(24, 16, 2, 6, 40, use_pos_encoding=self.mode == "fixed")
        self.transformer_o = Transformer(24, 16, 2, 6, 40, use_pos_encoding=self.mode == "fixed")
        self.transformer_p = Transformer(24, 16, 2, 6, 40, use_pos_encoding=self.mode == "fixed")

        self.linear_c = nn.Sequential(
            nn.Linear(384, 350),
            nn.Linear(350, 300),
            nn.Linear(300, 250),
            nn.Linear(250, 200),
            nn.Linear(200, 150),
            nn.Linear(150, 100),
            nn.Linear(100, 50),
            nn.Linear(50, 7),
        )
        self.linear_o = nn.Sequential(
            nn.Linear(384, 350),
            nn.Linear(350, 300),
            nn.Linear(300, 250),
            nn.Linear(250, 200),
            nn.Linear(200, 150),
            nn.Linear(150, 100),
            nn.Linear(100, 50),
            nn.Linear(50, 7),
        )
        self.linear_p = nn.Sequential(
            nn.Linear(384, 350),
            nn.Linear(350, 300),
            nn.Linear(300, 250),
            nn.Linear(250, 200),
            nn.Linear(200, 150),
            nn.Linear(150, 100),
            nn.Linear(100, 50),
            nn.Linear(50, 7),
        )

        # 辅助张量改用「非持久化 buffer」：不写入 state_dict（历史权重仍可加载），
        # 但会随 model.to(device) 一起迁移，CPU/GPU 通用。
        self.register_buffer("example", torch.zeros(1, 1, 1, 8, 8), persistent=False)

        self.register_buffer(
            "average_array_chl",
            torch.as_tensor(
                np.load(rf'processed_data/chl/step5_sliced/mean/{region}.npy'),
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "average_array_o2",
            torch.as_tensor(
                np.load(rf'processed_data/o2/step5_sliced/mean/{region}.npy'),
                dtype=torch.float32,
            ),
            persistent=False,
        )
        self.register_buffer(
            "average_array_nppv",
            torch.as_tensor(
                np.load(rf'processed_data/nppv/step5_sliced/mean/{region}.npy'),
                dtype=torch.float32,
            ),
            persistent=False,
        )

        land_mask = np.load(rf'land_mask/step5_sliced/{region}.npy')
        land_mask_tensor = torch.as_tensor(land_mask, dtype=torch.float32)
        land_mask_tensor = land_mask_tensor.unsqueeze(dim=0).unsqueeze(dim=0)
        self.register_buffer("land_mask_tensor", land_mask_tensor, persistent=False)
        
        self.ag_atm1 = aggregate_atm(3, 1, mode=self.mode)
        self.ag_atm2 = aggregate_atm(6, 2, mode=self.mode)
        self.ag_atm3 = aggregate_atm(9, 3, mode=self.mode)
        # self.ag_3atm1 = aggregate_3atm(3, 1)
        # self.ag_3atm2 = aggregate_3atm(6, 2)
        # self.ag_3atm3 = aggregate_3atm(9, 3)
        self.clstm_1 = ConvLSTMFusion(6, 3)
        self.clstm_2 = ConvLSTMFusion(12, 6)


        self.c1 = nn.Parameter(torch.tensor(0.3))  # 初始化为0.3
        self.c2 = nn.Parameter(torch.tensor(0.3))  # 初始化为0.3
        self.c3 = nn.Parameter(torch.tensor(0.4))  # 初始化为0.4
        self.o1 = nn.Parameter(torch.tensor(0.3))  # 初始化为0.3
        self.o2 = nn.Parameter(torch.tensor(0.3))  # 初始化为0.3
        self.o3 = nn.Parameter(torch.tensor(0.4))  # 初始化为0.4
        self.p1 = nn.Parameter(torch.tensor(0.3))  # 初始化为0.3
        self.p2 = nn.Parameter(torch.tensor(0.3))  # 初始化为0.3
        self.p3 = nn.Parameter(torch.tensor(0.4))  # 初始化为0.4

    def _post_transformer(self, x):
        """legacy：保留历史 ReLU；fixed：直接输出。"""
        return torch.relu(x) if self.mode == "legacy" else x

    def _head(self, head, x):
        """legacy：8 层线性直接串联；fixed：层间插入 GELU（参数形状不变）。"""
        if self.mode == "legacy":
            return head(x)
        last = len(head) - 1
        for i, layer in enumerate(head):
            x = layer(x)
            if i < last:
                x = torch.nn.functional.gelu(x)
        return x

    def forward(self, f1, f2, f3):

        f1 = f1.unsqueeze(dim=1)  # chl
        f2 = f2.unsqueeze(dim=1)  # o2
        f3 = f3.unsqueeze(dim=1)  # nppv

        # 1
        x1_1 = self.Encoder1[:2](f1)  # 64*3*20*7*7  # chl
        x2_1 = self.Encoder2[:2](f2)  # 64*3*20*7*7  # o2
        x3_1 = self.Encoder3[:2](f3)  # 64*3*20*7*7  # nppv

        # 2
        x1_2 = self.Encoder1[2:5](x1_1)  # 64*6*19*5*5  # chl
        x2_2 = self.Encoder2[2:5](x2_1)  # 64*6*19*5*5  # o2
        x3_2 = self.Encoder3[2:5](x3_1)  # 64*6*19*5*5  # nppv
        # 3
        x1_3 = self.Encoder1[5:8](x1_2)  # 64*9*18*3*3  # chl
        x2_3 = self.Encoder2[5:8](x2_2)  # 64*9*18*3*3  # o2
        x3_3 = self.Encoder3[5:8](x3_2)  # 64*9*18*3*3  # nppv

        #1_add
        # print('x1_1, x3_1')
        x1_1, x3_1 = self.clstm_1(x1_1, x3_1)
        # x1_1, x3_1 = self.ag_atm1(x1_1, x3_1)
        # print('x1_2, x3_2')
        # x1_2, x3_2 = self.clstm_2(x1_2, x3_2)
        x1_2, x3_2 = self.ag_atm2(x1_2, x3_2)
        # print('x1_3, x3_3')
        x1_3, x3_3 = self.ag_atm3(x1_3, x3_3)
        w_c = torch.softmax(torch.stack([self.c1, self.c2, self.c3]), dim=0)
        w_o = torch.softmax(torch.stack([self.o1, self.o2, self.o3]), dim=0)
        w_p = torch.softmax(torch.stack([self.p1, self.p2, self.p3]), dim=0)
        # print('weights of components: ', w_c, w_o, w_p)
        
        # CHL
        x1_1_c = self.Encoder4(x1_1)
        x1_2_c = self.Encoder5(x1_2)
        x1_3_c = self.Encoder6(x1_3)
        # x_add_c = (x1_1_c + x1_2_c + x1_3_c) / 3
        x_add_c = w_c[0] * x1_1_c + w_c[1] * x1_2_c + w_c[2] * x1_3_c
        x_add_c = x_add_c.squeeze().unsqueeze(0)
        x_trans_c = self.transformer_c(x_add_c) # 64*384
        x_trans_c = self._post_transformer(x_trans_c)

        # O2
        x2_1_o = self.Encoder7(x2_1)
        x2_2_o = self.Encoder8(x2_2)
        x2_3_o = self.Encoder9(x2_3)
        # x_add_o = (x2_1_o + x2_2_o + x2_3_o) / 3
        x_add_o = w_o[0] * x2_1_o + w_o[1] * x2_2_o + w_o[2] * x2_3_o
        x_add_o = x_add_o.squeeze().unsqueeze(0)
        x_trans_o = self.transformer_o(x_add_o)  # 64*384
        x_trans_o = self._post_transformer(x_trans_o)

        # NPPV
        x3_1_p = self.Encoder10(x3_1)
        x3_2_p = self.Encoder11(x3_2)
        x3_3_p = self.Encoder12(x3_3)
        # x_add_p = (x3_1_p + x3_2_p + x3_3_p) / 3
        x_add_p = w_p[0] * x3_1_p + w_p[1] * x3_2_p + w_p[2] * x3_3_p
        x_add_p = x_add_p.squeeze().unsqueeze(0)
        x_trans_p = self.transformer_p(x_add_p)  # 64*384
        x_trans_p = self._post_transformer(x_trans_p)

        # MLP
        xc = self._head(self.linear_c, x_trans_c)  # 64*7
        xo = self._head(self.linear_o, x_trans_o)  # 64*7
        xp = self._head(self.linear_p, x_trans_p)  # 64*7

        list1 = []
        for i in range(xc.shape[1]):
            tensor_xc = ((xc[:, i]).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1)).expand_as(
                self.example)
            list1.append(tensor_xc)
        xc_expand = torch.cat(list1, dim=2)
        xc = xc_expand.squeeze(dim=1)
        xc = (xc + self.average_array_chl.unsqueeze(dim=0).unsqueeze(dim=0).expand_as(xc)) * self.land_mask_tensor

        list2 = []
        for i in range(xo.shape[1]):
            tensor_xo = ((xo[:, i]).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1)).expand_as(
                self.example)
            list2.append(tensor_xo)
        xo_expand = torch.cat(list2, dim=2)
        xo = xo_expand.squeeze(dim=1)
        xo = (xo + self.average_array_o2.unsqueeze(dim=0).unsqueeze(dim=0).expand_as(xo)) * self.land_mask_tensor

        list3 = []
        for i in range(xp.shape[1]):
            tensor_xp = ((xp[:, i]).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1).unsqueeze(dim=1)).expand_as(
                self.example)
            list3.append(tensor_xp)
        xp_expand = torch.cat(list3, dim=2)
        xp = xp_expand.squeeze(dim=1)
        xp = (xp + self.average_array_nppv.unsqueeze(dim=0).unsqueeze(dim=0).expand_as(xp)) * self.land_mask_tensor

        return xc, xo, xp


class Model_COP(nn.Module):
    """
    COP 预报模型（叶绿素 / 溶解氧 / 初级生产力）。

    参数:
    region : 区域编号，如 "4_4"
    mode   : "legacy"（默认，兼容历史权重）或 "fixed"（修复版前向）
    device : None / "cpu" / "cuda" / torch.device；不再硬编码 .cuda()
    """

    def __init__(self, region, mode="legacy", device=None):
        super(Model_COP, self).__init__()
        self.model = STF_DFN(region, mode=mode, device=device)
        if device is not None:
            self.to(torch.device(device))

    def forward(self, x1, x2, x3):
        xc, xo, xp = self.model(x1, x2, x3)
        return xc, xo, xp


# x1 = torch.randn(1, 21, 8, 8).cuda()
# x2 = torch.randn(1, 21, 8, 8).cuda()
# x3 = torch.randn(1, 21, 8, 8).cuda()
#
# model = Model_COP('5_8')
# xc, xo, xp = model(x1, x2 ,x3)
# print(xc.shape, xo.shape, xp.shape)

