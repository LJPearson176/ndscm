"""
Brainiac Dataset Builder
========================
Aggregates individual Brainiac Parquet files into a unified training tensor
for a specific sector (Block-Diagonal Training).

Usage:
    builder = BrainiacDataBuilder()
    data, nodes = builder.build_sector_dataset(Sector.CORP)
"""

import os
import torch
import pandas as pd
import numpy as np
import glob
from typing import Tuple, List, Optional
from src.model.schema_v3_brainiac import Sector, BrainiacSchema

class BrainiacDataBuilder:
    
    def __init__(self, base_dir="data/historical/brainiac"):
        self.base_dir = base_dir
        
    def build_sector_dataset(self, sector: Sector) -> Tuple[pd.DataFrame, List[str]]:
        """
        Loads all .parquet files for a given sector, aligns them by date,
        and returns a sorted DataFrame (ready for NOTEARS) + list of node names.
        """
        # 1. Identify Sector Directory
        sector_slug = sector.name.lower().split(" ")[0] # e.g. 'corp', 'energy'
        sector_dir = os.path.join(self.base_dir, sector_slug)
        
        if not os.path.exists(sector_dir):
            raise FileNotFoundError(f"Directory not found: {sector_dir}")
            
        # 2. Find parquet files
        files = glob.glob(f"{sector_dir}/*.parquet")
        if not files:
            raise ValueError(f"No parquet files found in {sector_dir}")
            
        print(f"🏗️  Building dataset for {sector.name} ({len(files)} files)...")
        
        # 3. Load and Merge
        dfs = []
        node_names = []
        
        for f in files:
            # Extract Node ID from filename (e.g. NVDA_PRICE.parquet -> NVDA_PRICE)
            node_id = os.path.basename(f).replace('.parquet', '')
            
            # Load
            df = pd.read_parquet(f)
            
            # Ensure index is datetime (parquet stores indices well, but verifying)
            if 'date' in df.columns:
                df = df.set_index('date')
                
            # Normalize Timezone (Strip TZ to match all datasets)
            if df.index.tz is not None:
                df.index = df.index.tz_convert(None)
            
            # Keeps only 'value' column, rename to Node ID
            clean_df = df[['value']].rename(columns={'value': node_id})
            
            dfs.append(clean_df)
            node_names.append(node_id)
            
        # 4. Alignment (Outer Join to preserve all data, then fill)
        merged = pd.concat(dfs, axis=1, join='outer')
        merged.sort_index(inplace=True)
        
        # 5. Handle Missing Data (Interpolate extensive gaps for robust training)
        merged = merged.interpolate(method='time', limit=30) # Allow larger gaps for weekly data
        merged = merged.fillna(method='bfill').fillna(method='ffill')
        merged.dropna(inplace=True)
        
        print(f"✅ Aligned Data Shape: {merged.shape} (Dates: {merged.index.min().date()} to {merged.index.max().date()})")
        
        return merged, sorted(node_names)

    def get_tensor(self, df: pd.DataFrame) -> torch.Tensor:
        """Converts DataFrame to PyTorch tensor (Time, Nodes)."""
        return torch.tensor(df.values, dtype=torch.float32)
