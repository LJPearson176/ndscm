"""
Phase 5 Verification: Hierarchical Pooling
Tests SAGPool integration with MAH-NDSCM agents.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import torch
from src.graph.hierarchical_pooling import HierarchicalPooling, MultiScaleODE
from torch_geometric.data import Data

def test_phase5():
    """Test Phase 5 hierarchical pooling."""
    print("="*60)
    print("MAH-NDSCM Phase 5 Verification")
    print("="*60)
    
    tests = []
    
    # Test 1: SAGPool compression
    try:
        num_micro = 50
        node_dim = 4
        
        x = torch.randn(num_micro, node_dim)
        edge_index = torch.randint(0, num_micro, (2, 150))
        data = Data(x=x, edge_index=edge_index)
        
        pooling = HierarchicalPooling(node_dim, ratio=0.2)
        macro_data, perm, score = pooling(data)
        
        num_macro = macro_data.x.size(0)
        compression = 100 * (1 - num_macro / num_micro)
        
        print(f"✅ SAGPool: {num_micro} → {num_macro} nodes ({compression:.0f}% compression)")
        tests.append(True)
    except Exception as e:
        print(f"❌ SAGPool failed: {e}")
        tests.append(False)
    
    # Test 2: Multi-scale ODE
    try:
        model = MultiScaleODE(node_dim, num_micro, pool_ratio=0.2)
        
        dz_micro, dz_macro = model(torch.tensor([0.0]), data)
        
        if dz_micro.shape == (num_micro, node_dim) and dz_macro.shape[1] == node_dim:
            print(f"✅ MultiScaleODE: micro {dz_micro.shape}, macro {dz_macro.shape}")
            tests.append(True)
        else:
            print(f"❌ MultiScaleODE: wrong shapes")
            tests.append(False)
    except Exception as e:
        print(f"❌ MultiScaleODE failed: {e}")
        tests.append(False)
    
    # Test 3: Consistency loss
    try:
        loss = model.consistency_loss(x, macro_data.x, perm)
        
        if loss.item() >= 0:
            print(f"✅ Consistency loss: {loss.item():.6f}")
            tests.append(True)
        else:
            print(f"❌ Consistency loss: negative")
            tests.append(False)
    except Exception as e:
        print(f"❌ Consistency loss failed: {e}")
        tests.append(False)
    
    # Test 4: Unpooling
    try:
        x_unpooled = pooling.unpool(macro_data.x, perm, num_micro)
        
        if x_unpooled.shape == (num_micro, node_dim):
            print(f"✅ Unpooling: {macro_data.x.shape} → {x_unpooled.shape}")
            tests.append(True)
        else:
            print(f"❌ Unpooling: wrong shape")
            tests.append(False)
    except Exception as e:
        print(f"❌ Unpooling failed: {e}")
        tests.append(False)
    
    print("="*60)
    passed, total = sum(tests), len(tests)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 Phase 5 COMPLETE - Hierarchical pooling functional!")
        print("\nCapabilities:")
        print("  - Micro→macro node aggregation")
        print("  - Multi-scale ODE solver")
        print("  - Consistency constraints")
        print("  - Reversible pooling")
        return 0
    else:
        print("⚠️  Some tests failed.")
        return 1

if __name__ == "__main__":
    sys.exit(test_phase5())
