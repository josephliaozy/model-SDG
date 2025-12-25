import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block
    用于动态调整特征通道的权重（例如：模型自动判断当前是‘速度’更重要还是‘加速度’更重要）
    """

    def __init__(self, channel, reduction=4):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class MixScaleConv(nn.Module):
    """
    混合尺度卷积模块
    并行使用不同尺寸的卷积核，分别捕捉时间依赖、空间依赖和时空联合依赖
    """

    def __init__(self, in_channels, out_channels):
        super(MixScaleConv, self).__init__()
        self.out_channels = out_channels

        # 分支1: 1x1 卷积 (降维/特征变换)
        self.conv1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1)

        # 分支2: 3x1 卷积 (专注时间轴 Time-axis)
        self.conv_t = nn.Conv2d(in_channels, out_channels // 4, kernel_size=(3, 1), padding=(1, 0))

        # 分支3: 1x3 卷积 (专注空间轴 Node-axis，即相邻节点)
        self.conv_s = nn.Conv2d(in_channels, out_channels // 4, kernel_size=(1, 3), padding=(0, 1))

        # 分支4: 3x3 卷积 (时空联合)
        self.conv_st = nn.Conv2d(in_channels, out_channels // 4, kernel_size=(3, 3), padding=1)

        self.fusion = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        # x: [B, C, T, N]
        x1 = self.conv1(x)
        xt = self.conv_t(x)
        xs = self.conv_s(x)
        xst = self.conv_st(x)

        # 拼接所有分支
        out = torch.cat([x1, xt, xs, xst], dim=1)
        out = self.fusion(out)
        out = self.norm(out)
        return self.act(out)


class Advanced_FSDH(nn.Module):
    """
    Advanced FSDH - 增强版时空导数处理模块
    集成：多尺度差分 + 通道注意力 + 混合卷积
    """

    def __init__(self, in_dim, out_dim, lags=[1, 3]):
        super(Advanced_FSDH, self).__init__()
        self.lags = lags
        # 输入通道 = 原始特征 + lag1速度 + lag1加速度 + lag3速度...
        # 基础特征1个 + 每个lag产生(速度+加速度)2个
        self.expanded_dim = in_dim * (1 + 2 * len(lags))

        # 1. 降维与特征预处理
        self.pre_conv = nn.Sequential(
            nn.Conv2d(self.expanded_dim, out_dim * 2, kernel_size=1),
            nn.BatchNorm2d(out_dim * 2),
            nn.GELU()
        )

        # 2. 通道注意力 (让模型学习不同导数的重要性)
        self.se_block = SEBlock(out_dim * 2)

        # 3. 混合尺度卷积 (核心特征提取)
        self.mix_conv = MixScaleConv(out_dim * 2, out_dim)

        # 4. 最终投影
        self.projection = nn.Linear(out_dim, out_dim)

    def compute_multiscale_derivatives(self, x):
        """
        计算多尺度差分
        """
        B, T, N, D = x.shape
        features = [x]  # 列表存储所有特征，首先放入原始输入

        for lag in self.lags:
            if T <= lag:
                # 如果时间步太短，无法计算lag，则填充0
                zeros = torch.zeros_like(x)
                features.append(zeros)  # velocity placeholder
                features.append(zeros)  # acceleration placeholder
                continue

            # --- 1. 计算一阶导数 (Velocity) ---
            # V_t = X_t - X_{t-lag}
            vel = torch.zeros_like(x)
            vel[:, lag:, :, :] = x[:, lag:, :, :] - x[:, :-lag, :, :]

            # --- 2. 计算二阶导数 (Acceleration) ---
            # A_t = V_t - V_{t-lag}
            acc = torch.zeros_like(x)
            acc[:, lag:, :, :] = vel[:, lag:, :, :] - vel[:, :-lag, :, :]

            features.extend([vel, acc])

        return torch.cat(features, dim=-1)  # [B, T, N, expanded_dim]

    def forward(self, x):
        # x: [B, T, N, D]

        # 1. 计算多尺度导数并拼接
        # 输出 shape: [B, T, N, D * (1 + 2*len(lags))]
        multi_scale_feat = self.compute_multiscale_derivatives(x)

        # 2. 维度变换适配 Conv2d
        # [B, Channels, T, N]
        x_in = multi_scale_feat.permute(0, 3, 1, 2)

        # 3. 预处理 + 注意力机制
        feat = self.pre_conv(x_in)
        feat = self.se_block(feat)  # 动态加权

        # 4. 混合卷积提取时空趋势
        feat = self.mix_conv(feat)  # [B, out_dim, T, N]

        # 5. 还原维度
        out = feat.permute(0, 2, 3, 1)  # [B, T, N, out_dim]
        return self.projection(out)


# ==========================================
# 测试代码
# ==========================================
if __name__ == '__main__':
    # 模拟数据
    batch_size = 32
    time_steps = 12
    num_nodes = 50
    feature_dim = 64
    output_dim = 64

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(batch_size, time_steps, num_nodes, feature_dim).to(device)

    # 初始化增强版模块
    # lags=[1, 3] 表示同时计算 "瞬时变化" 和 "3个时间步的短期趋势"
    model = Advanced_FSDH(in_dim=feature_dim, out_dim=output_dim, lags=[1, 2]).to(device)

    # 前向传播
    output = model(dummy_input)

    print(f"输入: {dummy_input.shape}")
    print(f"输出: {output.shape}")  # 应为 [32, 12, 50, 64]

    # 打印参数量，看看是否增加适中
    param_count = sum(p.numel() for p in model.parameters())
    print(f"模块参数量: {param_count}")

    # 验证梯度传播
    loss = output.sum()
    loss.backward()
    print("✅ 反向传播测试通过")