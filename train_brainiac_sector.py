"""
Brainiac Sector Training Script
===============================
Trains a Causal Model (NOTEARS) on a specific V3 sector.
Demonstrates the "Block-Diagonal" discovery strategy.

Usage:
    python3 train_brainiac_sector.py --sector CORP
"""

import os
import argparse
import pandas as pd
import numpy as np
import json
from src.model.schema_v3_brainiac import Sector
from src.data.brainiac_builder import BrainiacDataBuilder
from src.discovery.notears_engine import CausalDiscoveryEngine
from sklearn.preprocessing import StandardScaler

def train_sector(sector_name: str):
    # 1. Resolve Sector Enum
    try:
        sector = Sector[sector_name.upper()]
    except KeyError:
        print(f"❌ Invalid sector: {sector_name}. Available: {[s.name for s in Sector]}")
        return

    print(f"\n🧠 Training Brainiac Causal Model for Sector: {sector.name}...")
    
    # 2. Build Dataset
    builder = BrainiacDataBuilder()
    try:
        df, node_names = builder.build_sector_dataset(sector)
    except Exception as e:
        print(f"❌ Error building dataset: {e}")
        return

    # 3. Preprocess (Standardize)
    scaler = StandardScaler()
    df_norm = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    
    print(f"📊 Data ready: {df_norm.shape} (Normalized)")
    
    # 4. Train NOTEARS
    print("🚀 Launching NOTEARS Engine (Block-Diagonal Mode)...")
    engine = CausalDiscoveryEngine(lambda_1=0.2, loss_type='l2') # Slightly stricter penalty for smaller graph
    adj_matrix = engine.learn_structure(df_norm, node_names)
    
    # 5. Extract & Save Results
    # Count edges
    edge_count = (np.abs(adj_matrix) > 0).sum()
    sparsity = float(1.0 - (edge_count / (len(node_names)**2)))
    
    print("\n" + "="*40)
    print(f"✅ Training Complete (Sector: {sector.name})")
    print(f"   Nodes: {len(node_names)}")
    print(f"   Edges: {edge_count}")
    print(f"   Sparsity: {sparsity:.1%}")
    print("="*40)
    
    # Save Matrix
    save_dir = "data/processed/causal_graphs"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    filename = f"{save_dir}/brainiac_{sector.name.lower()}.npy"
    np.save(filename, adj_matrix)
    print(f"💾 Adjacency Matrix saved to {filename}")
    
    # Save Feature Names (Metadata)
    meta_file = f"{save_dir}/brainiac_{sector.name.lower()}_meta.json"
    with open(meta_file, 'w') as f:
        json.dump({
            "sector": sector.name,
            "nodes": node_names,
            "sparsity": sparsity,
            "edges": int(edge_count) # Native int
        }, f, indent=2)
    print(f"📝 Metadata saved to {meta_file}")

    # 6. Print Top Relationships
    print("\n🔝 Top Discovered Relationships:")
    relationships = []
    for i in range(len(node_names)):
        for j in range(len(node_names)):
            weight = adj_matrix[i, j]
            if weight != 0:
                relationships.append((node_names[i], node_names[j], weight))
                
    # Sort by absolute weight
    relationships.sort(key=lambda x: abs(x[2]), reverse=True)
    
    for src, dst, w in relationships[:10]:
        print(f"   {src:15s} → {dst:15s} ({w:+.3f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sector", type=str, default="CORP", help="Sector key (e.g. CORP, ENERGY, CRYPTO)")
    args = parser.parse_args()
    
    train_sector(args.sector)
