"""
Brainiac Fusion Training Script
===============================
Stitches together multiple sectors (CORP, ENERGY, CODE) into a single "Super-Graph"
to discover Inter-Sector Causality (e.g. Code -> Capital).

Hypothesis:
    - GIT_PYTORCH -> NVDA_PRICE
    - OIL_BRENT -> XOM_PRICE
    - DOCKER_PULLS -> MSFT_PRICE

Usage:
    python3 train_brainiac_fusion.py
"""

import os
import pandas as pd
import numpy as np
import json
import logging
from functools import reduce

from src.model.schema_v3_brainiac import Sector
from src.data.brainiac_builder import BrainiacDataBuilder
from src.discovery.notears_engine import CausalDiscoveryEngine
from sklearn.preprocessing import StandardScaler

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(name)s - %(message)s')
logger = logging.getLogger("BrainiacFusion")

def add_causal_lags(df: pd.DataFrame, lag_days: int = 5) -> pd.DataFrame:
    """
    Creates lagged copies of Geopolitical Risk nodes.
    This allows NOTEARS to find 'Delayed Causality'.
    """
    # Identify Geopol nodes dynamically
    from src.model.schema_v3_brainiac import BrainiacSchema
    geopol_nodes = [n.id for n in BrainiacSchema.get_sector_nodes(Sector.GEOPOL)]
    
    # Filter for nodes actually present in the DF
    risk_nodes = [c for c in df.columns if c in geopol_nodes]
    
    if not risk_nodes:
        print("⚠️ No Geopol nodes found for lagging.")
        return df

    print(f"\n⏳ Generating {lag_days}-Day Lags for: {risk_nodes}")
    
    for node in risk_nodes:
        # Create a new column: e.g., TAIWAN_STRAIT_LAG5
        lagged_name = f"{node}_LAG{lag_days}"
        df[lagged_name] = df[node].shift(lag_days)
        
    # Drop the rows that now have NaNs at the start
    return df.dropna()

def train_fusion():
    print("\n🧠 Initiating Brainiac Fusion: CORP + ENERGY + CODE + GEOPOL...")
    
    # 1. Define Target Sectors
    sectors = [Sector.CORP, Sector.ENERGY, Sector.CODE, Sector.GEOPOL]
    builder = BrainiacDataBuilder()
    
    sector_dfs = []
    
    # 2. Load Each Sector
    for sector in sectors:
        print(f"📥 Loading Sector: {sector.name}...")
        try:
            df, _ = builder.build_sector_dataset(sector)
            sector_dfs.append(df)
        except Exception as e:
            print(f"❌ Error loading {sector.name}: {e}")
            return

    # 3. Fusion (Merge all sectors)
    print("🔗 Stitching Super-Graph...")
    fusion_df = reduce(lambda left, right: pd.merge(left, right, left_index=True, right_index=True, how='outer'), sector_dfs)
    fusion_df.sort_index(inplace=True)
    
    # 4. Global Alignment & Filling
    fusion_df = fusion_df.interpolate(method='time', limit=30)
    fusion_df = fusion_df.fillna(method='bfill').fillna(method='ffill')
    fusion_df.dropna(inplace=True)
    
    # --- LAGGED FUSION UPGRADE ---
    # Apply Time Lag to Risk Nodes (e.g. 5 days for narrative digestion)
    fusion_df = add_causal_lags(fusion_df, lag_days=5)
    
    node_names = list(fusion_df.columns)
    print(f"✅ Fusion Dataset Ready: {fusion_df.shape}")
    print(f"   Date Range: {fusion_df.index.min().date()} -> {fusion_df.index.max().date()}")
    print(f"   Nodes ({len(node_names)}): {node_names[:5]} ...")

    # 5. Preprocess
    scaler = StandardScaler()
    df_norm = pd.DataFrame(scaler.fit_transform(fusion_df), columns=node_names, index=fusion_df.index)

    # 6. Train NOTEARS (The "Brainiac" Run)
    print("\n🚀 Launching NOTEARS Engine (Inter-Sector Mode)...")
    # Using slightly higher lambda because graph is larger (20+ nodes) to prevent overfitting
    engine = CausalDiscoveryEngine(lambda_1=0.25, loss_type='l2') 
    adj_matrix = engine.learn_structure(df_norm, node_names)
    
    # 7. Analyze Results
    edge_count = (np.abs(adj_matrix) > 0).sum()
    sparsity = float(1.0 - (edge_count / (len(node_names)**2)))
    
    print("\n" + "="*40)
    print(f"✅ Fusion Training Complete")
    print(f"   Nodes: {len(node_names)}")
    print(f"   Edges: {edge_count}")
    print(f"   Sparsity: {sparsity:.1%}")
    print("="*40)
    
    # Save
    save_dir = "data/processed/causal_graphs"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    np.save(f"{save_dir}/brainiac_fusion.npy", adj_matrix)
    with open(f"{save_dir}/brainiac_fusion_meta.json", 'w') as f:
        json.dump({
            "type": "fusion",
            "sectors": [s.name for s in sectors],
            "nodes": node_names,
            "edges": int(edge_count),
            "sparsity": sparsity
        }, f, indent=2)

    # 8. Hunt for Alpha (Cross-Sector Links)
    print("\n🔎 Hunting for 'Code -> Capital' Alpha:")
    
    cross_sector_links = []
    
    # We need to know which node belongs to which sector to filter 'Cross-Sector'
    # Simple heuristic: Check prefix or use Schema
    # But for now, just print all strong edges
    
    relationships = []
    for i in range(len(node_names)):
        for j in range(len(node_names)):
            weight = adj_matrix[i, j]
            if abs(weight) > 0:
                src = node_names[i]
                dst = node_names[j]
                relationships.append((src, dst, weight))
    
    # Sort by strength
    relationships.sort(key=lambda x: abs(x[2]), reverse=True)
    
    for src, dst, w in relationships[:20]:
        print(f"   {src:15s} → {dst:15s} ({w:+.3f})")

if __name__ == "__main__":
    train_fusion()
