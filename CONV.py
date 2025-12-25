import torch
import torch.nn as nn

# 测试卷积层
class Conv1dTest(nn.Module):
    def __init__(self, patch_len, patch_num):
        super(Conv1dTest, self).__init__()

        # 定义 Conv1d 层
        self.conv1 = nn.Conv1d(patch_num, patch_num, patch_len, patch_len, groups=patch_num)

    def forward(self, x):
        return self.conv1(x)

# 测试函数
def test_conv1d():
    # 定义一些参数
    B = 16  # batch size
    C = 64  # 输入通道数
    T = 12  # 序列长度
    patch_len = 4  # 卷积核大小
    patch_num = 12  # 输出的通道数

    # 创建随机输入张量，形状为 [B, C, T]
    input_data = torch.randn(B, C, T)

    # 创建 Conv1dTest 模型
    conv_test = Conv1dTest(patch_len, patch_num)

    # 执行前向传播
    output_data = conv_test(input_data)

    # 打印输入和输出的形状
    print("Input shape:", input_data.shape)
    print("Output shape:", output_data.shape)

# 运行测试
if __name__ == "__main__":
    test_conv1d()
