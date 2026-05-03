import os
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from scipy import signal
import random


# ==========================================
# 1. 特征提取函数
# ==========================================
def extract_psd_features(eeg_epoch, fs=250):
    bands = {'Delta': (1, 4), 'Theta': (4, 8), 'Alpha': (8, 13), 'Beta': (13, 30), 'Gamma': (30, 50)}
    num_channels = eeg_epoch.shape[0]
    feature_matrix = np.zeros((num_channels, len(bands)))

    freqs, psd = signal.welch(eeg_epoch, fs=fs, nperseg=fs * 2, axis=-1)
    for i, (band_name, (f_min, f_max)) in enumerate(bands.items()):
        idx_band = np.logical_and(freqs >= f_min, freqs <= f_max)
        feature_matrix[:, i] = np.mean(psd[:, idx_band], axis=1)
    return feature_matrix


# ==========================================
# 2. 高效版脑电数据集 (内置特征计算)
# ==========================================
class EEGPSDDataset(Dataset):
    def __init__(self, train_base_dir):
        super().__init__()
        self.train_base_dir = train_base_dir
        self.samples = []  # 存放 [30, 5] 的特征矩阵
        self.labels = []
        self.subject_ids = []
        self._load_data()

    def _load_data(self):
        sub_folders = ['正常人', '抑郁症患者']
        for folder_name in sub_folders:
            folder_path = os.path.join(self.train_base_dir, folder_name)
            if not os.path.exists(folder_path): continue

            for file_name in os.listdir(folder_path):
                if not file_name.endswith('.mat'): continue

                file_path = os.path.join(folder_path, file_name)
                subject_id = file_name.split('.')[0]

                try:
                    with h5py.File(file_path, 'r') as f:
                        eeg_neu_raw = np.array(f['EEG_data_neu']).T
                        eeg_pos_raw = np.array(f['EEG_data_pos']).T

                        eeg_neu = eeg_neu_raw.T if eeg_neu_raw.shape[0] > eeg_neu_raw.shape[1] else eeg_neu_raw
                        eeg_pos = eeg_pos_raw.T if eeg_pos_raw.shape[0] > eeg_pos_raw.shape[1] else eeg_pos_raw
                except Exception:
                    continue

                num_trials = 4
                points_per_trial = 12500

                # 提取中性情绪 (标签 0)
                for i in range(num_trials):
                    start = i * points_per_trial
                    end = (i + 1) * points_per_trial
                    trial_data = eeg_neu[:, start:end]
                    # 直接在此处提取特征，节省后续时间
                    feat = extract_psd_features(trial_data)
                    self.samples.append(feat)
                    self.labels.append(0)
                    self.subject_ids.append(subject_id)

                # 提取积极情绪 (标签 1)
                for i in range(num_trials):
                    start = i * points_per_trial
                    end = (i + 1) * points_per_trial
                    trial_data = eeg_pos[:, start:end]
                    feat = extract_psd_features(trial_data)
                    self.samples.append(feat)
                    self.labels.append(1)
                    self.subject_ids.append(subject_id)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.tensor(self.samples[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# ==========================================
# 3. 分类器模型
# ==========================================
class EEGClassifierMLP(nn.Module):
    def __init__(self, input_dim=150, hidden_dim=128):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(hidden_dim // 2, 2)
        )

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)
        return self.classifier(x_flat)


# ==========================================
# 4. 训练主流程
# ==========================================
if __name__ == '__main__':
    # 配置路径
    TRAIN_BASE_DIR = r"D:\生医工\赛题四数据集及说明文档\训练集"

    print("正在加载数据并提取特征，由于使用了特征预计算，这可能需要1-2分钟...")
    full_dataset = EEGPSDDataset(train_base_dir=TRAIN_BASE_DIR)
    print(f"数据处理完毕！总样本数: {len(full_dataset)}")

    # ---------------- 跨被试验证集划分 ----------------
    unique_subjects = list(set(full_dataset.subject_ids))
    random.seed(42)  # 固定随机种子以保证结果可复现
    random.shuffle(unique_subjects)

    # 抽取 20% 的被试作为验证集
    split_idx = int(len(unique_subjects) * 0.8)
    train_subjects = set(unique_subjects[:split_idx])
    val_subjects = set(unique_subjects[split_idx:])

    # 获取属于训练集和验证集的样本索引
    train_indices = [i for i, subj in enumerate(full_dataset.subject_ids) if subj in train_subjects]
    val_indices = [i for i, subj in enumerate(full_dataset.subject_ids) if subj in val_subjects]

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    print(f"训练集被试数: {len(train_subjects)}, 样本数: {len(train_dataset)}")
    print(f"验证集被试数: {len(val_subjects)}, 样本数: {len(val_dataset)}")

    # 构建 DataLoader
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # ---------------- 初始化模型与训练引擎 ----------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用 {device} 进行训练...")

    model = EEGClassifierMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)  # 添加权重衰减防止过拟合

    # ---------------- 开始训练 ----------------
    num_epochs = 30
    for epoch in range(num_epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

        train_acc = 100 * correct / total

        # 验证阶段
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()

        val_acc = 100 * val_correct / val_total

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] | Loss: {total_loss / len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    print("基线模型训练完成！")
    # 将训练好的模型权重保存到本地
    torch.save(model.state_dict(), "baseline_model.pth")
    print("模型权重已保存为 baseline_model.pth")