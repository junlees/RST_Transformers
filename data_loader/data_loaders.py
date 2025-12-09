from torchvision import datasets, transforms
from base import BaseDataLoader
import os
import itertools
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import data_loader.data_loader_utils as data_loader_utils

class MnistDataLoader(BaseDataLoader):
    """
    MNIST data loading demo using BaseDataLoader
    """
    def __init__(self, data_dir, batch_size, shuffle=True, validation_split=0.0, num_workers=1, training=True):
        trsfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        self.data_dir = data_dir
        self.dataset = datasets.MNIST(self.data_dir, train=training, download=True, transform=trsfm)
        super().__init__(self.dataset, batch_size, shuffle, validation_split, num_workers)

def preprocess_vibration_data(X_data, y_data, window_size=50, stride=25, period=100):
    """
    X_data: 진동 데이터 리스트
    y_data: 라벨 리스트 ('good', 'bad')
    Return: X_windows (N, 50, 1), y_windows (N, )
    """
    processed_windows = []
    processed_labels = []
    
    print(f"Starting Preprocessing for {len(X_data)} sequences with labels...")
    
    label_map = {'good': 0, 'bad': 1}
    
    for idx, (data_array, label_str) in enumerate(zip(X_data, y_data)):
        if len(data_array) < period * 2: continue
            
        try:
            df = pd.DataFrame(data_array, columns=['x', 'y', 'z'])
            
            # STL 분해
            res_x = seasonal_decompose(df['x'], model='additive', period=period, extrapolate_trend='freq').resid
            res_y = seasonal_decompose(df['y'], model='additive', period=period, extrapolate_trend='freq').resid
            res_z = seasonal_decompose(df['z'], model='additive', period=period, extrapolate_trend='freq').resid
            
            residuals = pd.DataFrame({'x': res_x, 'y': res_y, 'z': res_z}).dropna()
            if residuals.empty: continue

            # # t-sne정규화
            # tsne = TSNE(n_components=1, random_state=42)
            # tsne_1d = tsne.fit_transform(residuals)
            # scaler = StandardScaler()
            # norm_signal = scaler.fit_transform(tsne_1d).flatten()
            
            # # 슬라이싱 윈도우
            # n_windows = (len(norm_signal) - window_size) // stride + 1
            # if n_windows <= 0: continue

            # current_label = label_map.get(label_str, 0) # 매핑 안되면 0

            for i in range(n_windows):
                start = i * stride
                end = start + window_size
                window = norm_signal[start:end]
                
                processed_windows.append(window.reshape(-1, 1))
                processed_labels.append(current_label) 
            
        except Exception:
            continue
            
    return np.array(processed_windows), np.array(processed_labels)

class VibrationDataset(Dataset):
    def __init__(self, X_processed, y_processed, training=True):
        self.X = torch.FloatTensor(X_processed)
        self.y = torch.LongTensor(y_processed)
        self.training = training

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        data = self.X[idx]
        label = self.y[idx]
        
        if self.training:
            # train: Autoencoder는 Input이 Target
            return data, data
        else:
            # test: Input과 정답 라벨(0/1) 반환
            return data, label

class VibrationDataLoader(BaseDataLoader):
    def __init__(self, data_dir, batch_size, shuffle=True, validation_split=0.0, num_workers=1, 
                 window_size=50, stride=25, period=100, training=True):
        
        self.data_dir = Path(data_dir).absolute()
        self.machines = ["M01", "M02", "M03"]
        self.process_names = ["OP00","OP01","OP03","OP04","OP05","OP06","OP07","OP08","OP10","OP11","OP12"] #step drill
 
        if training:
            self.labels = ["good"] # train
        else:
            self.labels = ["good", "bad"] # test

        X_data_raw = []
        y_data_raw = []
        
        print(f"Loading raw data (Mode: {'Train' if training else 'Test'})...")
        
        for process_name, machine, label in itertools.product(self.process_names, self.machines, self.labels):
            target_path = self.data_dir / machine / process_name / label
            if not target_path.exists(): continue
                
            try:
                data_list, label_list = data_loader_utils.load_tool_research_data(
                    str(target_path), label=label, verbose=False
                )
                X_data_raw.extend(data_list)
                y_data_raw.extend([label] * len(data_list)) 
                
            except Exception as e:
                print(f"Failed: {target_path} {e}")

        # 전처리 (라벨 포함)
        X_final, y_final = preprocess_vibration_data(
            X_data_raw, y_data_raw, window_size, stride, period
        )
        
        print(f"Dataset Built. Shape: {X_final.shape}, Labels: {y_final.shape}")
        
        self.dataset = VibrationDataset(X_final, y_final, training=training)
        super().__init__(self.dataset, batch_size, shuffle, validation_split, num_workers)