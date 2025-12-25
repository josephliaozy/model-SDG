import torch
import torch.nn as nn

# 定义一个简单的神经网络，其中包含 BatchNorm1d
class SimpleNN(nn.Module):
    def __init__(self, input_shape):
        super(SimpleNN, self).__init__()
        self.input_shape = input_shape
        self.n_features = input_shape[3]  # C (features)

        # BatchNorm1d 层，用于归一化每个特征维度（C）
        self.batch_norm = nn.BatchNorm1d(self.n_features)

    def forward(self, x):
        B, T, N, C = x.shape

        # 展平数据的 B, T, N 维度，并将其传递给 BatchNorm1d
        x_flattened = torch.flatten(x, 0, 2)  # 将 [B, T, N, C] 转换为 [B * T * N, C]

        # 应用 BatchNorm1d 进行特征归一化
        x_normalized = self.batch_norm(x_flattened)  # BatchNorm1d 规范化操作

        # 将数据恢复为原始的 [B, T, N, C] 形状
        x_normalized = x_normalized.reshape(B, T, N, C)

        return x_normalized


# main 函数
def main():
    # 假设四维数据形状为 [B, T, N, C]
    B, T, N, C = 4, 5, 3, 2  # 批量大小 B=4，时间步长 T=5，节点数 N=3，特征数 C=2
    input_data = torch.randn(B, T, N, C)  # 随机生成一个形状为 [B, T, N, C] 的四维张量

    print("Input Data Shape:", input_data.shape)

    # 创建模型实例
    model = SimpleNN(input_shape=input_data.shape)

    # 通过模型进行前向传播
    output_data = model(input_data)

    # 打印输出数据的形状
    print("Normalized Output Data Shape:", output_data.shape)


# 启动程序
if __name__ == "__main__":
    main()
