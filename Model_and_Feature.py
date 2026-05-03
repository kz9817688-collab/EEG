import numpy as np
import torch
import torch.nn as nn
from scipy import signal


# ==========================================
# 第一部分：脑电频域特征提取模块
# ==========================================
def extract_psd_features(eeg_epoch, fs=250):
    """
    计算一段脑电信号在 5 个经典频段的功率谱密度 (PSD)

    :param eeg_epoch: numpy array, 维度为 [通道数, 采样点数]，例如 [30, 12500]
    :param fs: 采样率，赛题说明为 250Hz
    :return: numpy array, 维度为 [通道数, 5]，即提取后的特征
    """
    # 定义 5 个频段的边界 (Hz)
    bands = {
        'Delta': (1, 4),
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30),
        'Gamma': (30, 50)
    }

    num_channels = eeg_epoch.shape[0]
    num_bands = len(bands)

    # 初始化特征矩阵 [30, 5]
    feature_matrix = np.zeros((num_channels, num_bands))

    # 使用 Welch 方法计算 PSD
    # nperseg 设置为 fs*2 表示 2 秒一个窗口，可以获得 0.5Hz 的频率分辨率
    freqs, psd = signal.welch(eeg_epoch, fs=fs, nperseg=fs * 2, axis=-1)

    # 计算每个频段的平均能量
    for i, (band_name, (f_min, f_max)) in enumerate(bands.items()):
        # 找到对应频率范围的索引
        idx_band = np.logical_and(freqs >= f_min, freqs <= f_max)

        # 提取该频段内的能量并求平均（也可求和），这里对整个 psd 数组按条件切片操作
        # psd[:, idx_band] 取出了所有通道在该频段内的数据，按行求均值
        band_power = np.mean(psd[:, idx_band], axis=1)
        feature_matrix[:, i] = band_power

    return feature_matrix


# ==========================================
# 第二部分：PyTorch 分类器网络 (MLP)
# ==========================================
class EEGClassifierMLP(nn.Module):
    """
    基于脑电频域特征的全连接神经网络分类器
    """

    def __init__(self, num_channels=30, num_bands=5, hidden_dim=128, num_classes=2):
        super(EEGClassifierMLP, self).__init__()

        # 展平后的输入维度: 30通道 * 5频段 = 150
        input_dim = num_channels * num_bands

        # 构建序列化网络
        self.classifier = nn.Sequential(
            # 第一层
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),  # 批归一化，加速收敛，稳定训练
            nn.ReLU(),
            nn.Dropout(p=0.5),  # Dropout 防止过拟合 (由于跨被试差异大，Dropout很重要)

            # 第二层
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            # 输出层 (情绪类别定义：积极为1，中性为0，共2类)
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，维度应当是 [batch_size, 30, 5]
        :return: 输出张量，维度为 [batch_size, 2] (未经过Softmax的对数几率)
        """
        batch_size = x.size(0)

        # 1. 将特征展平：[batch_size, 30, 5] -> [batch_size, 150]
        x_flat = x.view(batch_size, -1)

        # 2. 送入网络分类
        logits = self.classifier(x_flat)

        return logits


# ==========================================
# 第三部分：代码联调与测试
# ==========================================
if __name__ == '__main__':
    print("--- 开始测试特征提取与网络前向传播 ---")

    # 模拟从 DataLoader 获取的一个 Batch 的原始脑电数据
    # 假设 batch_size = 16, 30通道, 12500个采样点
    dummy_raw_eeg = np.random.randn(16, 30, 12500)

    # 1. 批量进行特征提取
    print("正在计算 PSD 特征...")
    batch_features = []
    for i in range(dummy_raw_eeg.shape[0]):
        # 逐个样本提取特征
        feat = extract_psd_features(dummy_raw_eeg[i], fs=250)
        batch_features.append(feat)

    # 将列表转换为 NumPy 数组，再转换为 PyTorch Tensor
    batch_features = np.array(batch_features)
    tensor_features = torch.tensor(batch_features, dtype=torch.float32)

    print(f"特征提取完成！特征张量维度: {tensor_features.shape}")  # 预期: [16, 30, 5]

    # 2. 初始化分类模型
    model = EEGClassifierMLP(num_channels=30, num_bands=5, hidden_dim=128, num_classes=2)

    # 3. 将特征送入模型进行预测
    output = model(tensor_features)

    print(f"模型预测输出维度: {output.shape}")  # 预期: [16, 2]
    print("代码联调测试成功通过！")