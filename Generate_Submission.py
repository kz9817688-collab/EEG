import os
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from scipy import signal
import scipy.io as sio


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
# 2. 分类器模型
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
            nn.Linear(hidden_dim // 2, 2)  # 输出2类：0(中性), 1(积极)
        )

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)
        return self.classifier(x_flat)


# ==========================================
# 3. 预测与生成 Excel 逻辑
# ==========================================
def generate_submission(test_dir, model_path, output_filename="submission.xlsx"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"准备在 {device} 上进行预测...")

    model = EEGClassifierMLP().to(device)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"未找到模型权重: {model_path}。请先运行训练脚本保存模型！")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    results = []

    print("开始处理测试集数据...")
    for file_name in os.listdir(test_dir):
        if not file_name.endswith('.mat'):
            continue

        file_path = os.path.join(test_dir, file_name)
        user_id = file_name.split('.')[0]

        try:
            mat_data = sio.loadmat(file_path)

            data_keys = [k for k in mat_data.keys() if not k.startswith('__')]
            if not data_keys:
                print(f"警告：在 {file_name} 中未找到数据字段。跳过。")
                continue

            data_key = data_keys[0]
            eeg_test_raw = mat_data[data_key]

            if eeg_test_raw.shape[0] > eeg_test_raw.shape[1]:
                eeg_test = eeg_test_raw.T
            else:
                eeg_test = eeg_test_raw

            # [关键修复处] 切片参数修正
            num_trials = 8
            points_per_trial = 2500  # 之前误填为20000，正确应为2500[cite: 1]

            for trial_idx in range(num_trials):
                start_idx = trial_idx * points_per_trial
                end_idx = (trial_idx + 1) * points_per_trial

                if end_idx > eeg_test.shape[1]:
                    print(f"警告：{file_name} 数据长度不足以切分第 {trial_idx + 1} 段。")
                    break

                trial_data = eeg_test[:, start_idx:end_idx]

                feat = extract_psd_features(trial_data)
                feat_tensor = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(feat_tensor)
                    _, predicted = torch.max(outputs.data, 1)
                    emotion_label = predicted.item()

                results.append({
                    'user_id': user_id,
                    'trial_id': trial_idx + 1,
                    'Emotion label': emotion_label
                })

        except Exception as e:
            print(f"处理 {file_name} 时发生错误: {e}")
            continue

    if not results:
        print("没有生成任何结果，无法创建 Excel。")
        return

    df = pd.DataFrame(results)
    df = df[['user_id', 'trial_id', 'Emotion label']]

    try:
        df.to_excel(output_filename, index=False)
        print(f"\n太棒了！预测完成，提交文件已保存为: {output_filename}")
        print(f"总计生成了 {len(df)} 条预测结果 (预期应为 10名被试 * 8段 = 80条)。")
        print("以下是生成结果的前几行预览：")
        print(df.head(10))  # 打印前10行，正好能看到一个完整被试的8次预测
    except Exception as e:
        print(f"保存 Excel 文件失败: {e}")


if __name__ == '__main__':
    TEST_DIR = r"D:\生医工\赛题四数据集及说明文档\公开测试集"
    MODEL_PATH = "baseline_model.pth"

    generate_submission(test_dir=TEST_DIR, model_path=MODEL_PATH)