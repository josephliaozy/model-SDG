import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义 temporal_conv_layer 函数
def temporal_conv_layer(x, Kt, c_in, c_out, act_func='relu'):
    '''
    Temporal convolution layer.
    :param x: tensor, [batch_size, time_step, n_route, c_in].
    :param Kt: int, kernel size of temporal convolution.
    :param c_in: int, size of input channel.
    :param c_out: int, size of output channel.
    :param act_func: str, activation function.
    :return: tensor, [batch_size, time_step-Kt+1, n_route, c_out].
    '''
    B, T, N, D = x.shape  # B = batch_size, T = time_steps, N = nodes, D = features

    # 定义卷积操作 (在时间维度上进行卷积，节点维度不变)
    conv = nn.Conv2d(in_channels=D, out_channels=c_out, kernel_size=(Kt, 1), stride=1, padding=0)

    # 执行卷积操作
    x_conv = conv(x)

    # 根据激活函数选择处理方式
    if act_func == 'relu':
        return F.relu(x_conv)
    elif act_func == 'sigmoid':
        return torch.sigmoid(x_conv)
    else:
        raise ValueError(f"Activation function '{act_func}' is not supported.")

# 测试代码
def test_temporal_conv_layer():
    # 假设输入张量的形状是 (B, T, N, D)
    B = 16  # 批量大小
    T = 12  # 时间步长
    N = 170  # 节点数量
    D = 64  # 特征维度
    Kt = 3  # 卷积核大小
    c_in = D  # 输入通道数
    c_out = 32  # 输出通道数

    # 创建一个随机张量，形状为 (B, T, N, D)
    x = torch.randn(B, T, N, D)

    # 打印输入张量的形状
    print(f"Input tensor shape: {x.shape}")

    # 调用 temporal_conv_layer
    ZT = temporal_conv_layer(x, Kt, c_in, c_out, act_func='relu')

    # 打印输出张量的形状
    print(f"Output tensor shape: {ZT.shape}")

# 运行测试代码
test_temporal_conv_layer()
