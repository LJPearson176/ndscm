import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

class MacroCausalDataset(Dataset):
    """
    Adapter for Macro-Economic Data (GDELT + FRED).
    Converts CSV columns into Nodes in a Causal Graph.
    
    Structure:
    - Nodes: [Shipping_Cost, Gas_Price, CPI, News_Tone]
    - Edges: Learned dynamically by Attention.
    
    Output Shape: [Time, Nodes, Features=1] (per sample)
    """
    def __init__(self, csv_file="data/macro/macro_history.csv", window_size=30, predict_horizon=7):
        self.window_size = window_size
        self.full_seq_len = window_size + predict_horizon
        
        # Load
        try:
            df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
        except FileNotFoundError:
            print(f"⚠️  File {csv_file} not found. Returning empty dataset.")
            self.data_tensor = torch.empty(0)
            return

        # Normalize
        self.scaler = StandardScaler()
        # We normalize everything together? Or per feature?
        # The columns are distinct nodes.
        # We treat each column as a Node with 1 feature.
        # So we scale raw values.
        scaled_values = self.scaler.fit_transform(df.values)
        
        # Shape: [Total_Time, Nodes]
        self.raw_data = torch.FloatTensor(scaled_values)
        self.nodes_count = self.raw_data.shape[1]
        
        # Create Windows
        # We need sequences of length `window_size + predict_horizon` (for training)
        # or just `window_size` if we just want to ingest history.
        # Training usually requires predicting future, so we take full chunks.
        
        self.samples = []
        total_len = len(self.raw_data)
        
        for i in range(total_len - self.full_seq_len + 1):
            # [Seq_Len, Nodes]
            window = self.raw_data[i : i + self.full_seq_len]
            # Reshape to [Seq_Len, Nodes, Features=1]
            window = window.unsqueeze(-1)
            self.samples.append(window)
            
        if not self.samples:
            print("⚠️  Not enough data for windowing.")
            self.data_tensor = torch.empty(0)
        else:
            # Stack into [Batch, Time, Nodes, Features]
            # Actually __getitem__ returns one sample [Time, Nodes, Features]
            self.data_tensor = torch.stack(self.samples)
            print(f"✅ MacroCausalDataset Loaded. Shape: {self.data_tensor.shape}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.data_tensor[idx]

    def get_feature_names(self):
        # We can read columns again or hardcode if we stored them
        # For MVP we assume the order in CSV
        return ["Shipping", "Gas", "CPI", "News"]
