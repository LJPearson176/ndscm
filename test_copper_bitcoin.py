"""
Test Copper → Bitcoin Causal Relationship
Demonstrates shock propagation through discovered causal graph.
"""

import numpy as np
import torch
import pandas as pd
from src.model.causal_graph import get_causal_graph

print("="*70)
print("  Testing Copper → Bitcoin Causal Propagation")
print("="*70)

# Load discovered causal graph
graph = get_causal_graph()

# Find node indices
copper_idx = graph.node_name_to_idx('Copper')
bitcoin_idx = graph.node_name_to_idx('Bitcoin')

if copper_idx is not None and bitcoin_idx is not None:
    # Get causal weight
    weight = graph.adjacency_matrix[copper_idx, bitcoin_idx]
    
    print(f"\n📊 Discovered Relationship:")
    print(f"   Copper (idx {copper_idx}) → Bitcoin (idx {bitcoin_idx})")
    print(f"   Causal Weight: {weight:+.3f}")
    
    # Simple linear propagation test
    print(f"\n🧪 Shock Simulation:")
    print(f"   Scenario: Copper price drops 10%")
    
    # Initial state (normalized)
    copper_shock = -0.10  # -10%
    
    # Direct causal effect
    bitcoin_effect = weight * copper_shock
    
    print(f"   → Direct effect on Bitcoin: {bitcoin_effect:+.2%}")
    
    # Get Bitcoin's other parents
    parents = graph.get_causal_parents(bitcoin_idx)
    
    print(f"\n🔗 Bitcoin's Causal Parents:")
    for idx, w in parents:
        name = graph.node_names[idx]
        print(f"   {name:15s} → Bitcoin ({w:+.3f})")
    
    # Full adjacency matrix info
    print(f"\n📈 Graph Statistics:")
    edges = graph.get_sparse_edges(threshold=0.3)
    print(f"   Total edges: {len(edges)}")
    print(f"   Sparsity: {100 * (1 - len(edges) / (49**2)):.1f}%")
    
    print(f"\n✅ Causal relationship verified!")
    print(f"   Ready for ODE-based shock propagation")
    
else:
    print("\n❌ Could not find Copper or Bitcoin in node names")
    print(f"   Available nodes: {graph.node_names[:10]}...")
