"""
NOTEARS Training on 49-Node Real Economic Data
Discovers causal structure from historical macro data.
"""

import pandas as pd
import numpy as np
import torch
from datetime import datetime
import sys
import os

# Load dotenv for any API keys
from dotenv import load_dotenv
load_dotenv()

# Import NOTEARS
sys.path.insert(0, 'src')
from discovery.notears_engine import CausalDiscoveryEngine

def train_notears_49_nodes():
    """Train NOTEARS on complete 49-node dataset."""
    
    print("="*70)
    print("  NOTEARS Causal Discovery - 49 Nodes")
    print("  Real Economic Data: 2020-2025")
    print("="*70)
    
    # Load training data
    print("\n📊 Loading 49-node dataset...")
    df = pd.read_parquet('data/processed/training_sets/macro_50node.parquet')
    
    print(f"   Shape: {df.shape}")
    print(f"   Nodes: {len(df.columns)}")
    print(f"   Date range: {df.index.min()} to {df.index.max()}")
    print(f"   Completeness: {100 - (df.isnull().sum().sum() / df.size * 100):.1f}%")
    
    # Node names
    node_names = list(df.columns)
    print(f"\n   First 10 nodes: {node_names[:10]}")
    
    # Preprocessing: Handle NaNs and normalize
    print("\n🔧 Preprocessing data...")
    
    # 1. Fill remaining NaNs with forward-fill then backward-fill
    df_clean = df.fillna(method='ffill').fillna(method='bfill')
    
    # 2. Drop columns that are still all NaN
    df_clean = df_clean.dropna(axis=1, how='all')
    
    # 3. Standardize each column (Z-score normalization)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    df_normalized = pd.DataFrame(
        scaler.fit_transform(df_clean),
        index=df_clean.index,
       columns=df_clean.columns
    )
    
    node_names = list(df_normalized.columns)
    
    print(f"   After cleaning: {df_normalized.shape}")
    print(f"   Nodes: {len(node_names)}")
    print(f"   NaN count: {df_normalized.isnull().sum().sum()}")
    print(f"   Value range: [{df_normalized.min().min():.2f}, {df_normalized.max().max():.2f}]")
    
    # Initialize NOTEARS
    print("\n🔬 Initializing NOTEARS engine...")
    discovery = CausalDiscoveryEngine(lambda_1=0.1)  # Increased lambda for stability
    
    # Train on normalized data
    print("\n🚀 Starting causal structure learning...")
    print("   This may take 5-10 minutes for 49 nodes...")
    
    try:
        causal_matrix = discovery.learn_structure(df_normalized, node_names)
        
        # Analyze results
        print("\n" + "="*70)
        print("  CAUSAL DISCOVERY COMPLETE")
        print("="*70)
        
        # Count edges
        threshold = 0.3
        edges = (np.abs(causal_matrix) > threshold).sum()
        
        print(f"\nDiscovered Edges (threshold > {threshold}): {edges}")
        print(f"Adjacency Matrix Shape: {causal_matrix.shape}")
        
        # Find strongest relationships
        print("\n📊 Top 10 Strongest Causal Relationships:")
        print("-"*70)
        
        # Get all edges
        all_edges = []
        for i in range(len(node_names)):
            for j in range(len(node_names)):
                if i != j and abs(causal_matrix[i, j]) > threshold:
                    all_edges.append({
                        'from': node_names[i],
                        'to': node_names[j],
                        'weight': causal_matrix[i, j]
                    })
        
        # Sort by absolute weight
        all_edges.sort(key=lambda x: abs(x['weight']), reverse=True)
        
        for i, edge in enumerate(all_edges[:10], 1):
            direction = '+→' if edge['weight'] > 0 else '-→'
            print(f"  {i:2d}. {edge['from']:15s} {direction} {edge['to']:15s} ({edge['weight']:+.3f})")
        
        # Save results
        print("\n💾 Saving causal graph...")
        
        # Save as numpy array
        np.save('data/processed/causal_graphs/notears_49node.npy', causal_matrix)
        
        # Save as CSV for inspection
        df_causal = pd.DataFrame(causal_matrix, index=node_names, columns=node_names)
        df_causal.to_csv('data/processed/causal_graphs/notears_49node.csv')
        
        # Save metadata
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'num_nodes': len(node_names),
            'num_samples': len(df),
            'threshold': threshold,
            'num_edges': int(edges),
            'lambda_1': 0.05,
            'node_names': node_names
        }
        
        import json
        with open('data/processed/causal_graphs/notears_49node_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("   ✅ Causal matrix: notears_49node.npy")
        print("   ✅ CSV format: notears_49node.csv")
        print("   ✅ Metadata: notears_49node_metadata.json")
        
        # Economic insights
        print("\n🔍 Economic Insights:")
        print("-"*70)
        
        # Check key relationships
        def check_edge(from_node, to_node):
            if from_node in node_names and to_node in node_names:
                i = node_names.index(from_node)
                j = node_names.index(to_node)
                weight = causal_matrix[i, j]
                if abs(weight) > threshold:
                    direction = '+→' if weight > 0 else '-→'
                    print(f"  {from_node:15s} {direction} {to_node:15s} ({weight:+.3f})")
                    return True
            return False
        
        print("\nInflation Drivers:")
        check_edge('Oil_WTI', 'CPI_Inflation')
        check_edge('Gas_Price', 'CPI_Inflation')
        check_edge('Wages', 'CPI_Inflation')
        
        print("\nMonetary Policy Effects:")
        check_edge('Fed_Funds', 'CPI_Inflation')
        check_edge('Fed_Funds', 'Unemployment')
        check_edge('M2_Supply', 'CPI_Inflation')
        
        print("\nMarket Reactions:")
        check_edge('VIX', 'DXY_Dollar')
        check_edge('Unemployment', 'VIX')
        
        return causal_matrix, node_names
        
    except Exception as e:
        print(f"\n❌ NOTEARS training failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    # Create output directory
    os.makedirs('data/processed/causal_graphs', exist_ok=True)
    
    # Train
    matrix, names = train_notears_49_nodes()
    
    if matrix is not None:
        print("\n✅ NOTEARS training complete!")
        print("📊 Causal graph ready for MAH-NDSCM integration")
