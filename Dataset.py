import os
import h5py  # [变更处] 引入 h5py 替代 scipy.io
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class EEGEmotionDataset(Dataset):
    """
    脑电情绪识别训练集 Dataset
    用于遍历指定的训练集目录，使用 h5py 加载 v7.3 格式的 .mat 文件并切片。
    """

    def __init__(self, train_base_dir):
        super().__init__()
        self.train_base_dir = train_base_dir
        self.samples = []
        self.labels = []
        self.subject_ids = []

        self._load_data()

    def _load_data(self):
        sub_folders = ['正常人', '抑郁症患者']

        for folder_name in sub_folders:
            folder_path = os.path.join(self.train_base_dir, folder_name)

            if not os.path.exists(folder_path):
                print(f"警告：未找到目录 {folder_path}，请检查路径。")
                continue

            for file_name in os.listdir(folder_path):
                if not file_name.endswith('.mat'):
                    continue

                file_path = os.path.join(folder_path, file_name)
                subject_id = file_name.split('.')[0]

                try:
                    # [变更处] 使用 h5py 打开文件
                    with h5py.File(file_path, 'r') as f:
                        # [变更处] 提取数据。注意：h5py 读取的 MATLAB 数组通常是转置的。
                        # 我们加上 .T 将其从 (50000, 30) 转置回我们期望的 (30, 50000)
                        eeg_neu_raw = np.array(f['EEG_data_neu']).T
                        eeg_pos_raw = np.array(f['EEG_data_pos']).T

                        # 增加一个自适应的安全检查，确保无论底层是否转置，最终维度都是 [通道数, 采样点]
                        if eeg_neu_raw.shape[0] > eeg_neu_raw.shape[1]:
                            eeg_neu = eeg_neu_raw.T
                            eeg_pos = eeg_pos_raw.T
                        else:
                            eeg_neu = eeg_neu_raw
                            eeg_pos = eeg_pos_raw

                except Exception as e:
                    print(f"读取文件 {file_name} 失败: {e}")
                    continue

                # 切片参数
                num_trials = 4
                points_per_trial = 12500

                # 1. 处理中性情绪数据 (标签 0)
                for i in range(num_trials):
                    start_idx = i * points_per_trial
                    end_idx = (i + 1) * points_per_trial
                    trial_data = eeg_neu[:, start_idx:end_idx]

                    self.samples.append(trial_data)
                    self.labels.append(0)
                    self.subject_ids.append(subject_id)

                # 2. 处理积极情绪数据 (标签 1)
                for i in range(num_trials):
                    start_idx = i * points_per_trial
                    end_idx = (i + 1) * points_per_trial
                    trial_data = eeg_pos[:, start_idx:end_idx]

                    self.samples.append(trial_data)
                    self.labels.append(1)
                    self.subject_ids.append(subject_id)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.tensor(self.samples[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        subj_id = self.subject_ids[idx]
        return x, y, subj_id


# ================= 实际文件路径配置与测试 =================
if __name__ == '__main__':
    TRAIN_BASE_DIR = r"D:\生医工\赛题四数据集及说明文档\训练集"

    print("正在加载训练数据集，这可能需要一点时间...")
    dataset = EEGEmotionDataset(train_base_dir=TRAIN_BASE_DIR)

    print(f"数据集加载完毕！总样本数: {len(dataset)}")
    if len(dataset) > 0:
        print(f"预期样本数为 480，实际加载数为 {len(dataset)}。")

        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
        for batch_x, batch_y, batch_subj in dataloader:
            print(f"成功获取一个 Batch!")
            print(f"特征矩阵维度: {batch_x.shape}")
            print(f"标签维度: {batch_y.shape}")
            break