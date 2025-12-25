import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from functools import partial
from logging import getLogger
from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel


# ==========================================
# 1. 基础 Embedding 组件 (保持不变)
# ==========================================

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
        self.device = device
        self.feature_dim = feature_dim
        self.value_embedding = TokenEmbedding(feature_dim, embed_dim)
        self.graph = graph
        if self.graph == 1:
            self.value_embedding1 = TokenEmbedding(feature_dim, embed_dim)
        self.position_encoding = PositionalEncoding(embed_dim)
        self.add_time_in_day = add_time_in_day
        self.add_day_in_week = add_day_in_week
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
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


# ==========================================
# 2. [新模块] AdvancedTemporalBlock (双流时频增强)
# ==========================================

class SpectralFilter(nn.Module):
    """
    [辅助模块 - 频域]
    作用：提取全局周期性，过滤高频噪声。
    修复了之前的维度报错问题：明确对频率维度进行操作。
    """

    def __init__(self, dim, fft_len):
        super().__init__()
        self.fft_len = fft_len
        # 可学习的复数权重，直接调节频域特征
        self.complex_weight = nn.Parameter(torch.randn(dim, fft_len, 2, dtype=torch.float32) * 0.02)

        # 幅度门控：根据当前波形的能量分布，动态增强/抑制某些频率
        # 输入维度: fft_len (频率数量), 输出: fft_len
        self.amp_gate = nn.Sequential(
            nn.Linear(fft_len, fft_len),
            nn.ReLU(),
            nn.Linear(fft_len, fft_len),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, N, T, D]
        B, N, T, D = x.shape

        # 1. FFT
        x_fft = torch.fft.rfft(x, dim=2, norm='ortho')  # [B, N, F, D]

        # 2. 静态复数加权
        weight = torch.view_as_complex(self.complex_weight)  # [D, F]
        weight = weight.permute(1, 0).unsqueeze(0).unsqueeze(0)  # [1, 1, F, D]
        x_fft = x_fft * weight

        # 3. 动态幅度门控 (修复版)
        # 计算幅度: [B, N, F, D]
        amplitude = x_fft.abs()
        # 对 D 维度平均，得到每个节点在不同频率上的整体能量: [B, N, F]
        amp_energy = amplitude.mean(dim=-1)

        # 通过 MLP 生成 Mask: [B, N, F]
        mask = self.amp_gate(amp_energy)
        # 扩展回 [B, N, F, 1] 以便广播到 D
        mask = mask.unsqueeze(-1)

        x_fft = x_fft * mask.to(x_fft.dtype)

        # 4. iFFT
        return torch.fft.irfft(x_fft, n=T, dim=2, norm='ortho')


class MultiScaleConv1D(nn.Module):
    """
    [主模块 - 时域]
    作用：利用多尺度 1D 卷积捕捉局部突变。
    使用 Reshape (B*N) 技巧加速计算。
    """

    def __init__(self, dim):
        super().__init__()
        # 瓶颈层，保持维度不降，保证容量
        self.proj_in = nn.Conv1d(dim, dim, kernel_size=1)

        # 并行三个尺度的卷积
        self.conv_s = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)  # 局部
        self.conv_m = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)  # 中程
        self.conv_l = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)  # 远程

        # 融合层
        self.proj_out = nn.Conv1d(dim * 3, dim, kernel_size=1)
        self.norm = nn.BatchNorm1d(dim)
        self.act = nn.GELU()

    def forward(self, x):
        # 输入 x: [B, N, T, D] -> 需要变换为 [B*N, D, T]
        B, N, T, D = x.shape
        x_in = x.reshape(B * N, T, D).permute(0, 2, 1)  # [B*N, D, T]

        x_in = self.proj_in(x_in)

        s = self.conv_s(x_in)
        m = self.conv_m(x_in)
        l = self.conv_l(x_in)

        # 拼接融合
        out = torch.cat([s, m, l], dim=1)
        out = self.proj_out(out)
        out = self.norm(self.act(out + x_in))  # 残差连接

        # 还原形状: [B*N, D, T] -> [B, N, T, D]
        return out.permute(0, 2, 1).reshape(B, N, T, D)


class AdvancedTemporalBlock(nn.Module):
    """
    [最终集成模块]
    Time Stream (Conv) + Freq Stream (FFT) + Gated Fusion
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, out_dim)

        # 1. 频域辅助模块
        # T=12 -> F=7 (12//2 + 1)
        self.freq_module = SpectralFilter(out_dim, fft_len=12 // 2 + 1)

        # 2. 时域主模块
        self.time_module = MultiScaleConv1D(out_dim)

        # 3. 融合门控
        # 输入 2*D, 输出 D (Gate)
        self.fusion_gate = nn.Linear(out_dim * 2, out_dim)

        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x: [B, T, N, D_in]
        x = self.input_proj(x)
        # 调整维度为 [B, N, T, D] 以适配内部模块
        x = x.permute(0, 2, 1, 3)

        residual = x

        # 双流并行计算
        feat_freq = self.freq_module(x)  # [B, N, T, D]
        feat_time = self.time_module(x)  # [B, N, T, D]

        # 门控融合
        combined = torch.cat([feat_time, feat_freq], dim=-1)
        gate = torch.sigmoid(self.fusion_gate(combined))

        # 软切换: Gate 决定更相信时域还是频域
        fused = feat_time * gate + feat_freq * (1 - gate)

        x = residual + self.dropout(fused)
        x = self.norm(x)

        # 还原回 [B, T, N, D]
        return x.permute(0, 2, 1, 3)


# ==========================================
# 3. STEncoder (恢复你的空间模块 + 新时间模块)
# ==========================================

class STEncoder(nn.Module):
    def __init__(self, dim, geo_size, input_window, qkv_bias=False,
                 attn_drop=0., proj_drop=0., device=torch.device('cpu'), output_dim=1):
        super().__init__()

        # === A. 空间模块 (完全保留你原始的逻辑) ===
        self.node_embeddings = nn.Parameter(torch.randn(geo_size, 10), requires_grad=True)
        self.Linear3 = nn.Linear(dim, dim // 2)
        self.Linear2 = nn.Linear(dim, dim // 2)
        self.Linear1 = nn.Linear(dim, dim // 2)
        self.attn1 = nn.Parameter(torch.tensor([0.6]), requires_grad=True)
        self.attn2 = nn.Parameter(torch.tensor([0.4]), requires_grad=True)
        self.attn3 = nn.Parameter(torch.tensor([0.4]), requires_grad=True)

        # === B. 时间模块 (替换为增强版) ===
        # 输出维度设为 dim // 2，以便和空间拼接后总维度为 dim
        self.temporal_block = AdvancedTemporalBlock(in_dim=dim, out_dim=dim // 2)

        # === C. 投影层 ===
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        B, T, N, D = x.shape

        # -------------------------------
        # 1. 空间计算 (你的原始代码)
        # -------------------------------
        Ad = F.softmax((x @ x.permute(0, 1, 3, 2))[-1, T // 2, :, :], dim=-1)
        Aad = F.softmax(F.relu(torch.matmul(self.node_embeddings, self.node_embeddings.transpose(0, 1))), dim=1) + Ad
        x1 = x.reshape(-1, N, D)

        mask1 = torch.zeros(N, N, device=x.device)
        index = torch.topk(Aad, k=int(N * 0.6), dim=-1, largest=True)[1]
        mask1.scatter_(-1, index, 1.)
        attn1 = torch.where(mask1 > 0, Aad, torch.full_like(Aad, 0))

        mask2 = torch.zeros(N, N, device=x.device)
        index = torch.topk(Aad, k=int(N * 0.5), dim=-1, largest=True)[1]
        mask2.scatter_(-1, index, 1.)
        attn2 = torch.where(mask2 > 0, Aad, torch.full_like(Aad, 0))

        mask3 = torch.zeros(N, N, device=x.device)
        index = torch.topk(Aad, k=int(N * 0.4), dim=-1, largest=True)[1]
        mask3.scatter_(-1, index, 1.)
        attn3 = torch.where(mask3 > 0, Aad, torch.full_like(Aad, 0))

        out1 = self.Linear1((attn1 @ x1).reshape(B, T, N, D))
        out2 = self.Linear2((attn2 @ x1).reshape(B, T, N, D))
        out3 = self.Linear3((attn3 @ x1).reshape(B, T, N, D))
        ZS = out1 * self.attn1 + out2 * self.attn2 + out3 * self.attn3
        # ZS shape: [B, T, N, D//2]

        # -------------------------------
        # 2. 时间计算 (使用新模块)
        # -------------------------------
        ZT = self.temporal_block(x)
        # ZT shape: [B, T, N, D//2]

        # -------------------------------
        # 3. 融合 (Concat)
        # -------------------------------
        Z = torch.cat((ZS, ZT), dim=-1)  # [B, T, N, D]

        x = self.proj(Z)
        x = self.proj_drop(x)
        return x


# ==========================================
# 4. 其他组件 (保持原有)
# ==========================================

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
    def __init__(self, dim, geo_size, input_window, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, device=torch.device('cpu'),
                 type_ln="pre", output_dim=1):
        super().__init__()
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


# ==========================================
# 5. SDGFormer (原始 Loss 逻辑)
# ==========================================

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
                norm_layer=partial(nn.LayerNorm, eps=1e-6), device=self.device,
                output_dim=self.output_dim,
            ) for i in range(enc_depth)
        ])

        self.skip_convs = nn.ModuleList([
            nn.Conv2d(in_channels=self.embed_dim, out_channels=self.skip_dim, kernel_size=1)
            for _ in range(enc_depth)
        ])

        self.end_conv1 = nn.Conv2d(in_channels=self.input_window, out_channels=self.output_window, kernel_size=1,
                                   bias=True)
        self.end_conv2 = nn.Conv2d(in_channels=self.skip_dim, out_channels=self.output_dim, kernel_size=1, bias=True)

    def forward(self, batch, lap_mx=None):
        x = batch['X']
        enc = self.enc_embed_layer(x, lap_mx)

        skip = 0
        for i, encoder_block in enumerate(self.encoder_blocks):
            enc = encoder_block(enc, 1, 1, 1, 1)
            skip += self.skip_convs[i](enc.permute(0, 3, 2, 1))

        skip = self.end_conv1(F.relu(skip.permute(0, 3, 2, 1)))
        skip = self.end_conv2(F.relu(skip.permute(0, 3, 2, 1)))
        return skip.permute(0, 3, 2, 1)

    def predict(self, batch, lap_mx=None):
        return self.forward(batch, lap_mx)

    def get_loss_func(self, set_loss):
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