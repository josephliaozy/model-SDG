import torch
from torch import nn


class SeasonalityBlock(nn.Module):
    def __init__(self, seq_len, pred_len, patch_len, stride, padding_patch='end'):
        """
        Args:
            seq_len: 输入序列长度 (T)
            pred_len: 预测序列长度 (输出的T维度)
            patch_len: Patch的长度
            stride: Patch滑动的步长
            padding_patch: 填充方式 ('end' 或其他)
        """
        super(SeasonalityBlock, self).__init__()

        # Parameters
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch

        # Calculate Patch Num
        # Note: dim needs to be patch_len * patch_len because of the specific design
        # where the embedding projects to this size for the subsequent Conv1d.
        self.dim = patch_len * patch_len
        self.patch_num = (seq_len - patch_len) // stride + 1

        if padding_patch == 'end':
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
            self.patch_num += 1

        # Patch Embedding
        # Input to fc1: [Batch, Patch_num, patch_len]
        self.fc1 = nn.Linear(patch_len, self.dim)
        self.gelu1 = nn.GELU()
        self.bn1 = nn.BatchNorm1d(self.patch_num)

        # CNN Depthwise
        # Input channels: patch_num, Groups: patch_num (Depthwise)
        self.conv1 = nn.Conv1d(self.patch_num, self.patch_num,
                               patch_len, patch_len, groups=self.patch_num)
        self.gelu2 = nn.GELU()
        self.bn2 = nn.BatchNorm1d(self.patch_num)

        # Residual Stream
        self.fc2 = nn.Linear(self.dim, patch_len)

        # CNN Pointwise
        self.conv2 = nn.Conv1d(self.patch_num, self.patch_num, 1, 1)
        self.gelu3 = nn.GELU()
        self.bn3 = nn.BatchNorm1d(self.patch_num)

        # Flatten Head
        self.flatten1 = nn.Flatten(start_dim=-2)
        self.fc3 = nn.Linear(self.patch_num * patch_len, pred_len * 2)
        self.gelu4 = nn.GELU()
        self.fc4 = nn.Linear(pred_len * 2, pred_len)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [B, T, N, C]
               B: Batch size
               T: Time sequence length (seq_len)
               N: Number of variables/nodes
               C: Channels
        Returns:
            Output tensor of shape [B, Pred_Len, N, C]
        """
        B, T, N, C = x.shape
        assert T == self.seq_len, f"Input sequence length {T} does not match model seq_len {self.seq_len}"

        # 1. Reshape for Channel Independence (CI)
        # 将 B, N, C 全部合并为 Batch 维度处理，实现独立同分布处理
        # [B, T, N, C] -> [B, N, C, T] -> [B * N * C, T]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B * N * C, T)

        # 2. Patching Process
        if self.padding_patch == 'end':
            x = self.padding_patch_layer(x)  # 仅对最后维度(T)进行padding

        # Unfold to create patches
        # x: [Batch_Effective, Patch_num, Patch_len]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # 3. Patch Embedding
        x = self.fc1(x)  # Linear projection
        x = self.gelu1(x)
        x = self.bn1(x)  # BatchNorm over Patch_num dimension

        res = x  # Save for residual connection

        # 4. CNN Depthwise
        # Conv1d expects [Batch, Channels, Length]
        # Here x is [Batch_Effective, Patch_num, Dim]
        # patch_num is treated as Channels, Dim is Length
        x = self.conv1(x)
        x = self.gelu2(x)
        x = self.bn2(x)

        # 5. Residual Stream Logic
        # res: [Batch, Patch_num, Dim] -> [Batch, Patch_num, Patch_len]
        res = self.fc2(res)

        # x output from conv1 with stride=patch_len reduces dim from P^2 to P
        # x: [Batch, Patch_num, Patch_len]
        x = x + res

        # 6. CNN Pointwise
        x = self.conv2(x)
        x = self.gelu3(x)
        x = self.bn3(x)

        # 7. Flatten Head & Projection
        x = self.flatten1(x)  # [Batch_Effective, Patch_num * Patch_len]
        x = self.fc3(x)
        x = self.gelu4(x)
        x = self.fc4(x)  # [Batch_Effective, Pred_Len]

        # 8. Restore Dimensions
        # [B * N * C, Pred_Len] -> [B, N, C, Pred_Len]
        x = x.view(B, N, C, self.pred_len)

        # Permute back to [B, Pred_Len, N, C]
        x = x.permute(0, 3, 1, 2)

        return x


# ==========================================
# 测试 Main 代码
# ==========================================
if __name__ == "__main__":
    # 1. 定义超参数
    BATCH_SIZE = 16
    SEQ_LEN = 12  # 输入时间步 T
    PRED_LEN = 12  # 预测时间步
    NUM_NODES = 170  # 变量数 N
    CHANNELS = 64  # 通道数 C (如果是单变量预测通常为1，多变量预测也常把变量看作N)

    # 模型特定参数
    PATCH_LEN = 16
    STRIDE = 8
    PADDING_PATCH = 'end'

    print("=== 模型配置 ===")
    print(f"Input Shape: (B={BATCH_SIZE}, T={SEQ_LEN}, N={NUM_NODES}, C={CHANNELS})")
    print(f"Patch Len: {PATCH_LEN}, Stride: {STRIDE}")

    # 2. 实例化模型
    model = SeasonalityBlock(
        seq_len=SEQ_LEN,
        pred_len=PRED_LEN,
        patch_len=PATCH_LEN,
        stride=STRIDE,
        padding_patch=PADDING_PATCH
    )

    # 3. 创建模拟输入数据
    # 输入格式: [B, T, N, C]
    input_data = torch.randn(BATCH_SIZE, SEQ_LEN, NUM_NODES, CHANNELS)

    # 4. 前向传播
    try:
        output = model(input_data)

        print("\n=== 运行成功 ===")
        print(f"输入尺寸: {input_data.shape}")
        print(f"输出尺寸: {output.shape}")
        print(f"预期输出: ({BATCH_SIZE}, {PRED_LEN}, {NUM_NODES}, {CHANNELS})")

        # 验证维度是否符合预期
        expected_shape = (BATCH_SIZE, PRED_LEN, NUM_NODES, CHANNELS)
        assert output.shape == expected_shape, "输出维度不匹配！"
        print("维度检查通过。")

    except Exception as e:
        print(f"\n=== 运行出错 ===\n{e}")