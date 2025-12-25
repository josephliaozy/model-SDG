import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from functools import partial
from logging import getLogger
from einops import rearrange
from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.utils import load_adj


# ==========================================
# 1. 移植 TimeDetector 的核心辅助函数
# ==========================================

def D_matrix(N, device):
    """
    构造差分矩阵，用于 HP 滤波
    """
    D = torch.zeros(N - 1, N, device=device)
    D[:, 1:] = torch.eye(N - 1, device=device)
    D[:, :-1] -= torch.eye(N - 1, device=device)
    return D


class Hp_filter(nn.Module):
    """
    Hodrick Prescott Filter (HP滤波)
    用于将时间序列分解为 Trend (趋势) 和 Residual (残差/高频)
    """

    def __init__(self, lamb=6400):
        super(Hp_filter, self).__init__()
        self.lamb = lamb

    def forward(self, x):
        # x shape expectation: [Batch*Nodes, Feature, Time] based on permute usage
        # 但为了适配通用性，这里假设输入是 [B, D, T]
        N = x.shape[2]  # Time length
        D1 = D_matrix(N, x.device)
        D2 = D_matrix(N - 1, x.device)
        D = torch.mm(D2, D1)

        # 求解 HP 滤波公式: x = (I + lambda * D^T * D) * g
        # g = inv(...) * x
        # 注意：对于短序列，直接求逆是可以接受的；长序列可能需要优化
        H = torch.eye(N, device=x.device) + self.lamb * torch.mm(D.T, D)
        g = torch.matmul(torch.inverse(H), x.permute(0, 2, 1)).permute(0, 2, 1)
        res = x - g
        return res, g  # Residual, Trend


# ==========================================
# 2. 原有的基础模块 (保持不变)
# ==========================================

def drop_path(x, drop_prob=0., training=False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


class TokenEmbedding(nn.Module):
    def __init__(self, input_dim, embed_dim, norm_layer=None):
        super().__init__()
        self.token_embed = nn.Linear(input_dim, embed_dim, bias=True)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else nn.Identity()

    def forward(self, x):
        x = self.token_embed(x)
        x = self.norm(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, embed_dim).float()
        pe.require_grad = False
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, embed_dim, 2).float() * -(math.log(10000.0) / embed_dim)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)].unsqueeze(2).expand_as(x).detach()


class LaplacianPE(nn.Module):
    def __init__(self, lape_dim, embed_dim):
        super().__init__()
        self.embedding_lap_pos_enc = nn.Linear(lape_dim, embed_dim)

    def forward(self, lap_mx):
        lap_pos_enc = self.embedding_lap_pos_enc(lap_mx).unsqueeze(0).unsqueeze(0)
        return lap_pos_enc


class DataEmbedding(nn.Module):
    def __init__(self, feature_dim, embed_dim, lape_dim, graph, drop=0.,
                 add_time_in_day=False, add_day_in_week=False, device=torch.device('cpu')):
        super().__init__()
        self.add_time_in_day = add_time_in_day
        self.add_day_in_week = add_day_in_week
        self.device = device
        self.embed_dim = embed_dim
        self.feature_dim = feature_dim
        self.value_embedding = TokenEmbedding(feature_dim, embed_dim)
        self.graph = graph
        if self.graph == 1:
            self.value_embedding1 = TokenEmbedding(feature_dim, embed_dim)
        self.position_encoding = PositionalEncoding(embed_dim)
        if self.add_time_in_day:
            self.minute_size = 1440
            self.daytime_embedding = nn.Embedding(self.minute_size, embed_dim)
        if self.add_day_in_week:
            weekday_size = 7
            self.weekday_embedding = nn.Embedding(weekday_size, embed_dim)
        self.spatial_embedding = LaplacianPE(lape_dim, embed_dim)
        self.dropout = nn.Dropout(drop)

    def forward(self, x, lap_mx):
        origin_x = x
        x = self.value_embedding(origin_x[:, :, :, :self.feature_dim])
        if self.graph == 1:
            x += self.value_embedding1(origin_x[:, :, :, -self.feature_dim:])
        x += self.position_encoding(x)
        if self.add_time_in_day:
            x += self.daytime_embedding((origin_x[:, :, :, self.feature_dim] * self.minute_size).round().long())
        if self.add_day_in_week:
            x += self.weekday_embedding(origin_x[:, :, :, self.feature_dim + 1: self.feature_dim + 8].argmax(dim=3))
        x += self.spatial_embedding(lap_mx)
        x = self.dropout(x)
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class AttentionLayer(nn.Module):
    def __init__(self, model_dim, num_heads=8, mask=False):
        super().__init__()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask
        self.head_dim = model_dim // num_heads
        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query, key, value):
        batch_size = query.shape[0]
        tgt_length = query.shape[-2]
        src_length = key.shape[-2]
        query = self.FC_Q(query)
        key = self.FC_K(key)
        value = self.FC_V(value)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)
        key = key.transpose(-1, -2)
        attn_score = (query @ key) / self.head_dim ** 0.5
        if self.mask:
            mask = torch.ones(tgt_length, src_length, dtype=torch.bool, device=query.device).tril()
            attn_score.masked_fill_(~mask, -torch.inf)
        attn_score = torch.softmax(attn_score, dim=-1)
        out = attn_score @ value
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)
        out = self.out_proj(out)
        return out


class SelfAttentionLayer(nn.Module):
    def __init__(self, model_dim, feed_forward_dim=2048, num_heads=8, dropout=0, mask=False):
        super().__init__()
        self.attn = AttentionLayer(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.argumented_linear = nn.Linear(model_dim, model_dim)
        self.act1 = nn.GELU()
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, y=None, dim=-2, c=None, augment=False):
        x = x.transpose(dim, -2)
        augmented = None
        if c is not None:
            residual = c
        else:
            residual = x
        if y is None:
            out = self.attn(x, x, x)
            if augment is True:
                augmented = self.act1(self.argumented_linear(residual))
        else:
            y = y.transpose(dim, -2)
            out = self.attn(y, x, x)
        out = self.dropout1(out)
        if augmented is not None and augment is not False:
            out = self.ln1(residual + out + augmented)
        else:
            out = self.ln1(residual + out)
        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)
        out = out.transpose(dim, -2)
        return out


# ==========================================
# 3. 新定义的 TemporalTrendBlock (用于生成 ZT)
# ==========================================

class TemporalTrendBlock(nn.Module):
    """
    整合 TimeDetector 的思路：
    1. 使用 HP 滤波进行 Trend/Residual 分解
    2. 使用 Attention 分别处理两部分
    3. 融合得到时间维度的表征 ZT
    """

    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.1):
        super(TemporalTrendBlock, self).__init__()

        # HP Filter
        self.hp_filter = Hp_filter(lamb=6400)  # 根据数据周期调整 lambda (月/季=1600-14400, 日更低)

        # 双流 Attention
        # 这里的 Attention 作用于时间轴
        self.trend_attn = SelfAttentionLayer(model_dim=in_dim, feed_forward_dim=in_dim * 2, num_heads=num_heads,
                                             dropout=dropout)
        self.res_attn = SelfAttentionLayer(model_dim=in_dim, feed_forward_dim=in_dim * 2, num_heads=num_heads,
                                           dropout=dropout)

        # 融合层
        self.fusion = nn.Linear(in_dim * 2, out_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        # Input x: [Batch, Time, Nodes, Dim]
        B, T, N, D = x.shape

        # 为了进行时间分解，我们将 Batch 和 Nodes 合并，只保留 Time 和 Dim
        # Reshape to [Batch*Nodes, Dim, Time] for HP filter
        x_reshaped = x.permute(0, 2, 3, 1).reshape(B * N, D, T)

        # 1. HP Decomposition
        # res, trend shape: [B*N, D, T]
        res, trend = self.hp_filter(x_reshaped)

        # 2. Reshape back for Attention [Batch*Nodes, Time, Dim]
        res = res.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        # 3. Dual Attention (Temporal Attention)
        # SelfAttentionLayer 默认对 dim=-2 (Time) 进行操作
        res_feat = self.res_attn(res, dim=-2)  # [B*N, T, D]
        trend_feat = self.trend_attn(trend, dim=-2)  # [B*N, T, D]

        # 4. Fusion
        combined = torch.cat([res_feat, trend_feat], dim=-1)  # [B*N, T, 2*D]
        zt = self.fusion(combined)  # [B*N, T, out_dim]
        zt = self.act(zt)

        # 5. Reshape back to [Batch, Time, Nodes, out_dim]
        zt = zt.reshape(B, N, T, -1).permute(0, 2, 1, 3)  # [B, T, N, out_dim]
        zt = self.norm(zt)

        return zt


class TemporalDetailRefiner(nn.Module):
    """
    时序细节细化模块 (Temporal Detail Refiner)
    作用：捕捉 HP 滤波可能平滑掉的高频局部特征（如突发交通流变化），
    利用多尺度卷积增强模型对真实值的拟合能力。
    """

    def __init__(self, in_dim, out_dim, dropout=0.1):
        super().__init__()
        self.out_dim = out_dim

        # 1. 降维/特征变换
        self.pre_conv = nn.Conv2d(in_dim, out_dim, kernel_size=(1, 1))

        # 2. 多尺度时序卷积 (提取局部上下文)
        # Scale A: 短期波动 (Kernel=3)
        self.conv_short = nn.Conv2d(out_dim, out_dim, kernel_size=(3, 1), padding=(1, 0), groups=out_dim)
        # Scale B: 中期波动 (Kernel=5)
        self.conv_medium = nn.Conv2d(out_dim, out_dim, kernel_size=(5, 1), padding=(2, 0), groups=out_dim)

        # 3. 门控融合机制 (GLU变体)
        # 决定保留多少细节信息
        self.gate_conv = nn.Conv2d(out_dim, out_dim * 2, kernel_size=(1, 1))

        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x, zt_trend):
        """
        Args:
            x: 原始输入 [B, T, N, D] (包含所有原始细节)
            zt_trend: 上一个模块(TrendBlock)的输出 [B, T, N, D//2]
        Returns:
            zt_final: 融合后的时序特征 [B, T, N, D//2]
        """
        B, T, N, D = x.shape

        # 转换维度适配 Conv2d: [B, D, T, N]
        x_in = x.permute(0, 3, 1, 2)

        # 1. 映射到目标维度
        x_feat = self.pre_conv(x_in)  # [B, D//2, T, N]

        # 2. 并行提取多尺度细节
        short_feat = self.conv_short(x_feat)  # 局部细节 1
        med_feat = self.conv_medium(x_feat)  # 局部细节 2

        # 融合多尺度特征
        detail_feat = short_feat + med_feat
        detail_feat = self.act(detail_feat)

        # 3. 门控机制：根据 Trend 的信息决定保留多少 Detail
        # 我们希望 Detail 是对 Trend 的补充

        # 将 zt_trend 转为卷积维度
        zt_trend_perm = zt_trend.permute(0, 3, 1, 2)  # [B, D//2, T, N]

        # 拼接 Trend 和 Detail 计算门控值
        # gate_input = zt_trend_perm + detail_feat
        # gate_out = self.gate_conv(gate_input)
        # val, gate = torch.split(gate_out, self.out_dim, dim=1)
        # detail_refined = val * torch.sigmoid(gate)

        # 简化版残差增强：直接将细节加回 Trend
        # 这种方式训练更稳定，梯度传播更顺畅
        zt_fused = zt_trend_perm + self.dropout(detail_feat)

        # 还原维度 [B, T, N, D//2]
        zt_out = zt_fused.permute(0, 2, 3, 1)

        return self.norm(zt_out)
# ==========================================
# 4. 修改后的 STEncoder
# ==========================================

class STEncoder(nn.Module):
    def __init__(
            self, dim, geo_size, input_window, qkv_bias=False,
            attn_drop=0., proj_drop=0., device=torch.device('cpu'), output_dim=1,
    ):
        super().__init__()
        self.node_embeddings = nn.Parameter(torch.randn(geo_size, 10), requires_grad=True)
        self.Linear3 = nn.Linear(dim, dim // 2)
        self.Linear2 = nn.Linear(dim, dim // 2)
        self.Linear1 = nn.Linear(dim, dim // 2)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # 参数
        self.attn1 = torch.nn.Parameter(torch.tensor([0.6]), requires_grad=True)
        self.attn2 = torch.nn.Parameter(torch.tensor([0.4]), requires_grad=True)
        self.attn3 = torch.nn.Parameter(torch.tensor([0.4]), requires_grad=True)

        # === 集成 ZT 的生成模块 ===
        # ZT 需要是 dim // 2 维度，以便和 ZS (dim // 2) 拼接后变成 dim
        self.temporal_trend_block = TemporalTrendBlock(in_dim=dim, out_dim=dim // 2)

        # self.adj_mx, _ = load_adj("raw_data/PeMS08/adj_mx.pkl", "doubletransition")

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        B, T, N, D = x.shape  # [Batch, Time, Nodes, Dim]

        # --- ZS (Spatial) Calculation ---
        Ad = F.softmax((x @ x.permute(0, 1, 3, 2))[-1, T // 2, :, :], dim=-1)
        Aad = F.softmax(F.relu(torch.matmul(self.node_embeddings, self.node_embeddings.transpose(0, 1))), dim=1) + Ad

        x1 = x.reshape(-1, N, D)

        # 生成 Mask 并计算多跳注意力 (Spatial)
        mask1 = torch.zeros(N, N, device=x.device, requires_grad=False)
        mask2 = torch.zeros(N, N, device=x.device, requires_grad=False)
        mask3 = torch.zeros(N, N, device=x.device, requires_grad=False)

        index = torch.topk(Aad, k=int(N * 0.6), dim=-1, largest=True)[1]
        mask1.scatter_(-1, index, 1.)
        attn1 = torch.where(mask1 > 0, Aad, torch.full_like(Aad, 0))

        index = torch.topk(Aad, k=int(N * 0.5), dim=-1, largest=True)[1]
        mask2.scatter_(-1, index, 1.)
        attn2 = torch.where(mask2 > 0, Aad, torch.full_like(Aad, 0))

        index = torch.topk(Aad, k=int(N * 0.4), dim=-1, largest=True)[1]
        mask3.scatter_(-1, index, 1.)
        attn3 = torch.where(mask3 > 0, Aad, torch.full_like(Aad, 0))

        out1 = self.Linear1((attn1 @ x1).reshape(B, T, N, D))
        out2 = self.Linear2((attn2 @ x1).reshape(B, T, N, D))
        out3 = self.Linear3((attn3 @ x1).reshape(B, T, N, D))
        ZS = out1 * self.attn1 + out2 * self.attn2 + out3 * self.attn3

        ZT = self.temporal_trend_block(x)
        # ZT shape: [B, T, N, D//2]

        # --- Fusion ---
        Z = torch.cat((ZS, ZT), dim=-1)  # [B, T, N, D]

        x = self.proj(Z)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class STEncoderBlock(nn.Module):
    def __init__(
            self, dim, geo_size, input_window, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
            drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, device=torch.device('cpu'), type_ln="pre",
            output_dim=1,
    ):
        super().__init__()
        self.type_ln = type_ln
        self.norm1 = norm_layer(dim)
        self.st_attn = STEncoder(
            dim, geo_size=geo_size, input_window=input_window, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop, device=device, output_dim=output_dim,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        x = x + self.drop_path(
            self.st_attn(self.norm1(x), x_patterns, pattern_keys, geo_mask=geo_mask, sem_mask=sem_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class SDGFormer(AbstractTrafficStateModel):
    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)

        self._scaler = self.data_feature.get('scaler')
        self.num_nodes = self.data_feature.get("num_nodes", 1)
        self.feature_dim = self.data_feature.get("feature_dim", 1)

        self.ext_dim = self.data_feature.get("ext_dim", 0)
        self.num_batches = self.data_feature.get('num_batches', 1)
        self._logger = getLogger()
        self.dataset = config.get('dataset')
        self.embed_dim = config.get('embed_dim', 64)
        self.skip_dim = config.get("skip_dim", 256)
        lape_dim = config.get('lape_dim', 8)
        mlp_ratio = config.get("mlp_ratio", 4)
        qkv_bias = config.get("qkv_bias", True)
        drop = config.get("drop", 0.)
        attn_drop = config.get("attn_drop", 0.)
        drop_path = config.get("drop_path", 0.3)
        enc_depth = config.get("enc_depth", 6)
        type_ln = config.get("type_ln", "pre")
        self.graph = config.get('graph', 1)
        self.output_dim = config.get('output_dim', 1)
        self.input_window = config.get("input_window", 12)
        self.output_window = config.get('output_window', 12)
        add_time_in_day = config.get("add_time_in_day", True)
        add_day_in_week = config.get("add_day_in_week", True)
        self.device = config.get('device', torch.device('cpu'))
        self.world_size = config.get('world_size', 1)
        self.huber_delta = config.get('huber_delta', 1)
        self.quan_delta = config.get('quan_delta', 0.25)
        self.use_curriculum_learning = config.get('use_curriculum_learning', True)
        self.step_size = config.get('step_size', 2500)
        self.max_epoch = config.get('max_epoch', 200)
        self.task_level = config.get('task_level', 0)

        self.enc_embed_layer = DataEmbedding(
            self.feature_dim - self.ext_dim, self.embed_dim, lape_dim, self.graph, drop=drop,
            add_time_in_day=add_time_in_day, add_day_in_week=add_day_in_week, device=self.device,
        )

        enc_dpr = [x.item() for x in torch.linspace(0, drop_path, enc_depth)]
        self.encoder_blocks = nn.ModuleList([
            STEncoderBlock(
                dim=self.embed_dim, geo_size=self.num_nodes, input_window=self.input_window, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop, drop_path=enc_dpr[i], act_layer=nn.GELU,
                norm_layer=partial(nn.LayerNorm, eps=1e-6), device=self.device, type_ln=type_ln,
                output_dim=self.output_dim,
            ) for i in range(enc_depth)
        ])

        self.skip_convs = nn.ModuleList([
            nn.Conv2d(
                in_channels=self.embed_dim, out_channels=self.skip_dim, kernel_size=1,
            ) for _ in range(enc_depth)
        ])

        self.end_conv1 = nn.Conv2d(
            in_channels=self.input_window, out_channels=self.output_window, kernel_size=1, bias=True,
        )
        self.end_conv2 = nn.Conv2d(
            in_channels=self.skip_dim, out_channels=self.output_dim, kernel_size=1, bias=True,
        )

    def forward(self, batch, lap_mx=None):
        x = batch['X']  # [B, T, N, F]
        enc = self.enc_embed_layer(x, lap_mx)  # [B, T, N, D]

        skip = 0
        for i, encoder_block in enumerate(self.encoder_blocks):
            # 这里的参数传递保持不变，虽然 encoder_block forward 接收很多 mask 参数，但你这里传的是 1,1,1
            # 建议检查这里是否需要实际的 pattern 或 mask，如果不需要，保持原样即可
            enc = encoder_block(enc, 1, 1, 1, 1)
            skip += self.skip_convs[i](enc.permute(0, 3, 2, 1))

        skip = self.end_conv1(F.relu(skip.permute(0, 3, 2, 1)))
        skip = self.end_conv2(F.relu(skip.permute(0, 3, 2, 1)))
        return skip.permute(0, 3, 2, 1)

    def get_loss_func(self, set_loss):
        # 保持原有的 Loss 获取逻辑
        if set_loss.lower() not in ['mae', 'mse', 'rmse', 'mape', 'logcosh', 'huber', 'quantile', 'masked_mae',
                                    'masked_mse', 'masked_rmse', 'masked_mape', 'masked_huber', 'r2', 'evar']:
            self._logger.warning('Received unrecognized train loss function, set default mae loss func.')
        if set_loss.lower() == 'mae':
            lf = loss.masked_mae_torch
        elif set_loss.lower() == 'mse':
            lf = loss.masked_mse_torch
        elif set_loss.lower() == 'rmse':
            lf = loss.masked_rmse_torch
        elif set_loss.lower() == 'mape':
            lf = loss.masked_mape_torch
        elif set_loss.lower() == 'logcosh':
            lf = loss.log_cosh_loss
        elif set_loss.lower() == 'huber':
            lf = partial(loss.huber_loss, delta=self.huber_delta)
        elif set_loss.lower() == 'quantile':
            lf = partial(loss.quantile_loss, delta=self.quan_delta)
        elif set_loss.lower() == 'masked_mae':
            lf = partial(loss.masked_mae_torch, null_val=0)
        elif set_loss.lower() == 'masked_mse':
            lf = partial(loss.masked_mse_torch, null_val=0)
        elif set_loss.lower() == 'masked_rmse':
            lf = partial(loss.masked_rmse_torch, null_val=0)
        elif set_loss.lower() == 'masked_mape':
            lf = partial(loss.masked_mape_torch, null_val=0)
        elif set_loss.lower() == 'masked_huber':
            lf = partial(loss.masked_huber_loss, delta=self.huber_delta, null_val=0)
        elif set_loss.lower() == 'r2':
            lf = loss.r2_score_torch
        elif set_loss.lower() == 'evar':
            lf = loss.explained_variance_score_torch
        else:
            lf = loss.masked_mae_torch
        return lf

    def calculate_loss_without_predict(self, y_true, y_predicted, batches_seen=None, set_loss='masked_mae'):
        lf = self.get_loss_func(set_loss=set_loss)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
        if y_true.size()[1] > 12:
            return lf(y_predicted, y_true)
        if self.training:
            if batches_seen % self.step_size == 0 and self.task_level < self.output_window:
                self.task_level += 1
                self._logger.info('Training: task_level increase from {} to {}'.format(
                    self.task_level - 1, self.task_level))
                self._logger.info('Current batches_seen is {}'.format(batches_seen))

            tal_loss = 0
            for i in range(self.task_level):
                tal_loss += lf(y_predicted[:, i, :, :], y_true[:, i, :, :])
            return tal_loss / self.task_level

        else:
            return lf(y_predicted, y_true)

    def calculate_loss(self, batch, batches_seen=None, lap_mx=None):
        y_true = batch['y']
        y_predicted = self.predict(batch, lap_mx)
        return self.calculate_loss_without_predict(y_true, y_predicted, batches_seen)

    def predict(self, batch, lap_mx=None):
        return self.forward(batch, lap_mx)