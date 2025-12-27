"""
train_brainiac_fusion_v2.py
---------------------------
The "Omni-Fusion" Engine.
Aggregates ALL historical data in data/historical/brainiac/ to build the 100-Node World Model.

Features:
- Recursive Data Loading (Vacuum Mode)
- Smart Alignment (Filters out short-lived assets)
- High-Dim Causal Discovery (NOTEARS with strong L1)
"""

import os
import glob
import pandas as pd
import numpy as np
import logging
from functools import reduce
from src.discovery.notears_engine import CausalDiscoveryEngine
from src.model.schema_v3_brainiac import BrainiacSchema, Sector

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(name)s - %(message)s')
logger = logging.getLogger("BrainiacFusionV2")

DATA_ROOT = "data/historical/brainiac"
OUTPUT_DIR = "data/processed/causal_graphs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_all_nodes(root_dir: str) -> pd.DataFrame:
    """
    Recursively finds and loads all .parquet files.
    """
    files = glob.glob(f"{root_dir}/**/*.parquet", recursive=True)
    logger.info(f"📂 Found {len(files)} data files in {root_dir}")
    
    dfs = []
    
    for f in files:
        try:
            # Extract Node ID from filename (e.g. "CORP_NVDA.parquet" -> "CORP_NVDA")
            # Files in omni are like "CORP_NVDA.parquet"
            # Files in sectors are like "NVDA_PRICE.parquet"
            # We use the filename base as the column name.
            basename = os.path.basename(f).replace(".parquet", "")
            
            df = pd.read_parquet(f)
            
            # Standardization: Ensure index is datetime
            if 'date' in df.columns:
                df = df.set_index('date')
            
            # Ensure 'value' column or take the first numeric column
            if 'value' in df.columns:
                series = df['value']
            else:
                # Fallback: take first column
                series = df.iloc[:, 0]
            
            series.name = basename
            # Normalize index to timezone-naive
            if series.index.tz is not None:
                series.index = series.index.tz_localize(None)
                
            # Discard duplicate indices
            series = series[~series.index.duplicated(keep='first')]
                
            dfs.append(series)
            
        except Exception as e:
            logger.warning(f"⚠️  Skipping {f}: {e}")
            
    logger.info(f"✅ Loaded {len(dfs)} series into memory.")
    
    if not dfs:
        return pd.DataFrame()
        
    # Merge Strategy: Outer Join to see full extent
    logger.info("🔗 Merging series (Outer Join)...")
    full_df = pd.concat(dfs, axis=1) # concat is faster than reduce merge for aligned indices
    full_df.sort_index(inplace=True)
    
    return full_df

def smart_align(df: pd.DataFrame, min_valid_ratio=0.7) -> pd.DataFrame:
    """
    Filters out columns (nodes) that are too sparse (e.g. IPOd recently).
    Then drops rows to get a clean block.
    """
    # 1. Drop Columns with too many NaNs
    valid_ratio = df.count() / len(df)
    drop_cols = valid_ratio[valid_ratio < min_valid_ratio].index
    
    if len(drop_cols) > 0:
        logger.warning(f"🧹 Dropping {len(drop_cols)} sparse nodes (coverage < {min_valid_ratio*100}%): {list(drop_cols)}")
        df = df.drop(columns=drop_cols)
        
    # 2. Interpolate gaps
    df = df.interpolate(method='time', limit=10) # 10 days max gap
    
    # 3. Drop Rows with ANY NaNs remaining (Intersection)
    # But checking head/tail trimming first
    # We want the "Common Core" history.
    before = len(df)
    df_clean = df.dropna()
    after = len(df_clean)
    
    logger.info(f"✂️  Trimming Timeline: {before} -> {after} days (Aligned)")
    
    return df_clean

def train_omni_fusion():
    print("\n🧠 Initiating Brainiac V2 Omni-Fusion (100-Node Scale)...")
    
    # 1. Load Everything
    raw_df = load_all_nodes(DATA_ROOT)
    
    if raw_df.empty:
        print("❌ No data found.")
        return
        
    # 2. Smart Alignment
    # We define 'valid' as having at least 60% of the max range? 
    # Or strict intersection?
    # Let's try to keep nodes that cover most of 2020-2025.
    # Actually, concat aligns via date.
    # Max range is 2020-01-01 to 2025-12-26 (~1500 rows).
    # Nodes with < 1000 rows are suspicious.
    df_aligned = smart_align(raw_df, min_valid_ratio=0.5)
    
    node_names = list(df_aligned.columns)
    print(f"✅ Training Dataset Ready: {df_aligned.shape}")
    print(f"   Date Range: {df_aligned.index.min().date()} -> {df_aligned.index.max().date()}")
    print(f"   Nodes ({len(node_names)}): {node_names[:5]} ...")
    
    # 3. Preprocessing (Standard Scaling)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    df_norm = pd.DataFrame(scaler.fit_transform(df_aligned), columns=node_names, index=df_aligned.index)
    
    # 4. Run NOTEARS (High Sparsity Mode)
    # lambda_1 = 0.15 (Stronger L1 for 100 nodes to prevent "Hairball")
    print("🚀 Launching NOTEARS Engine (100-Node Mode)...")
    
    engine = CausalDiscoveryEngine(lambda_1=0.15, loss_type='l2') 
    adj_matrix = engine.learn_structure(df_norm, node_names)
    
    # 5. Save Artifacts
    np.save(f"{OUTPUT_DIR}/brainiac_omni.npy", adj_matrix)
    
    import json
    with open(f"{OUTPUT_DIR}/brainiac_omni_meta.json", 'w') as f:
        json.dump(node_names, f)
        
    print(f"\n💾 Saved Omni-Graph to {OUTPUT_DIR}/brainiac_omni.npy")

if __name__ == "__main__":
    train_omni_fusion()
