from torchvision import datasets, transforms
from base import BaseDataLoader
import os
import shutil
import random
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

def preprocess_vibration_data(X_data, y_data, filenames, window_size=50, window_count=10, stride=25, period=100, training=True):
    """
    X_data: 진동 데이터 리스트
    y_data: 라벨 리스트 ('good', 'bad')
    filenames: 파일 이름 리스트
    """
    processed_windows = []
    processed_labels = []
    processed_filenames = []
    
    print(f"Starting Preprocessing for {len(X_data)} sequences with labels...")
    
    label_map = {'good': 0, 'bad': 1}
    
    for idx, (data_array, label_str, filename) in enumerate(zip(X_data, y_data, filenames)):
        if len(data_array) < period * 2: continue
            
        try:
            df = pd.DataFrame(data_array, columns=['x', 'y', 'z'])
            
            # STL 분해
            res_x = seasonal_decompose(df['x'], model='additive', period=period, extrapolate_trend='freq').resid
            res_y = seasonal_decompose(df['y'], model='additive', period=period, extrapolate_trend='freq').resid
            res_z = seasonal_decompose(df['z'], model='additive', period=period, extrapolate_trend='freq').resid
            
            residuals = np.stack((res_x, res_y, res_z), axis = 0).T

            if np.any(np.isnan(residuals)):
                continue
            
            max_idx = len(residuals) - window_size
            
            if training:
                if max_idx + 1 >= window_count:
                    start_idx = np.random.choice(max_idx + 1, size=window_count, replace=False)
                else:
                    if max_idx < 0: continue
                    start_idx = np.random.choice(max_idx + 1, size=max_idx + 1, replace=False)
            else:
                if max_idx < 0: continue
                start_idx = np.arange(0, max_idx + 1, stride)

            slices = [residuals[i:i+window_size] for i in start_idx]
            norm_slices = []
            for slc in slices:
                scaler = StandardScaler()
                norm_slc = scaler.fit_transform(slc)
                norm_slices.append(norm_slc)
            
            processed_windows.extend(norm_slices)

            current_label = label_map.get(label_str, 0) # 매핑 안되면 0

            for _ in range(len(slices)):              
                processed_labels.append(current_label) 
                processed_filenames.append(filename)
            
        except Exception:
            continue
            
    return torch.FloatTensor(np.array(processed_windows)), torch.LongTensor(np.array(processed_labels)), processed_filenames

class VibrationDataset(Dataset):
    def __init__(self, X_processed, y_processed, filenames, training=True):
        self.X = X_processed if torch.is_tensor(X_processed) else torch.FloatTensor(X_processed)
        self.y = y_processed if torch.is_tensor(y_processed) else torch.LongTensor(y_processed)
        self.filenames = filenames
        self.training = training

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        data = self.X[idx]
        label = self.y[idx]
        filename = self.filenames[idx]
        
        if self.training:
            # train: Autoencoder는 Input이 Target
            return data, data
        else:
            # test: Input과 정답 라벨(0/1) 반환
            return data, label, filename

def prepare_data_split(source_dir, target_dir, ratios={'train': 0.8, 'val': 0.1, 'test': 0.1}):
    if target_dir.exists():
        return

    print(f"Creating data split at {target_dir}...")
    target_dir.mkdir(parents=True)
    
    for split in ratios.keys():
        (target_dir / split).mkdir()

    machines = ["M01", "M02", "M03"]
    process_names = ["OP00","OP01","OP03","OP04","OP05","OP06","OP07","OP08","OP10","OP11","OP12"]
    labels = ["good", "bad"]
    
    for machine in machines:
        for process in process_names:
            for label in labels:
                src_path = source_dir / machine / process / label
                if not src_path.exists():
                    continue
                
                files = list(src_path.glob('*.h5'))
                random.shuffle(files)
                
                if label == 'bad':
                    splits = {
                        'train': [],
                        'val': [],
                        'test': files
                    }
                else:
                    n_total = len(files)
                    n_train = int(n_total * ratios['train'])
                    n_val = int(n_total * ratios['val'])
                    
                    splits = {
                        'train': files[:n_train],
                        'val': files[n_train:n_train+n_val],
                        'test': files[n_train+n_val:]
                    }
                
                for split_name, split_files in splits.items():
                    dest_path = target_dir / split_name / machine / process / label
                    dest_path.mkdir(parents=True, exist_ok=True)
                    for f in split_files:
                        shutil.copy(f, dest_path / f.name)
    print("Data split creation complete.")

class VibrationDataLoader(BaseDataLoader):
    def __init__(self, data_dir, batch_size, shuffle=True, validation_split=0.0, num_workers=1, 
                 window_size=50, window_count = 10, stride=25, period=100, training=True, split=None,
                 split_ratios={'train': 0.8, 'val': 0.1, 'test': 0.1}):
        
        self.data_dir_raw = Path(data_dir).absolute()
        self.split_dir = self.data_dir_raw.parent / 'data_split'
        
        prepare_data_split(self.data_dir_raw, self.split_dir, ratios=split_ratios)
        
        if split:
            self.split = split
        else:
            self.split = 'train' if training else 'test'
            
        self.data_dir = self.split_dir / self.split
        
        # Save params for split_validation
        self.window_size = window_size
        self.window_count = window_count
        self.stride = stride
        self.period = period
        self.num_workers = num_workers
        self.batch_size = batch_size
        self.split_ratios = split_ratios

        self.machines = ["M01", "M02", "M03"]
        self.process_names = ["OP00","OP01","OP03","OP04","OP05","OP06","OP07","OP08","OP10","OP11","OP12"] #step drill
 
        if training:
            self.labels = ["good"] # train
        else:
            self.labels = ["good", "bad"] # test

        X_data_raw = []
        y_data_raw = []
        filenames_raw = []
        
        print(f"Loading data from {self.data_dir} (Split: {self.split})...")
        
        for process_name, machine, label in itertools.product(self.process_names, self.machines, self.labels):
            target_path = self.data_dir / machine / process_name / label
            if not target_path.exists(): continue
                
            try:
                data_list, file_labels = data_loader_utils.load_tool_research_data(
                    str(target_path), label=label, verbose=False
                )
                X_data_raw.extend(data_list)
                y_data_raw.extend([label] * len(data_list))
                filenames_raw.extend(file_labels)
                
            except Exception as e:
                print(f"Failed: {target_path} {e}")

        # 전처리 (라벨 포함)
        X_final, y_final, filenames_final = preprocess_vibration_data(
            X_data_raw, y_data_raw, filenames_raw, window_size, window_count, stride, period, training=training
        )
        
        print(f"Dataset Built. Shape: {X_final.shape}, Labels: {y_final.shape}")
        
        self.dataset = VibrationDataset(X_final, y_final, filenames_final, training=training)
        super().__init__(self.dataset, batch_size, shuffle, 0.0, num_workers)

    def split_validation(self):
        if self.split == 'train':
            return VibrationDataLoader(
                data_dir=self.data_dir_raw,
                batch_size=self.batch_size,
                shuffle=False,
                validation_split=0.0,
                num_workers=self.num_workers,
                window_size=self.window_size,
                window_count=self.window_count,
                stride=self.stride,
                period=self.period,
                training=True,
                split='val',
                split_ratios=self.split_ratios
            )
        return None