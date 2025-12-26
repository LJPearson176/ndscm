"""
MAH-NDSCM v2.0 Phase 1 Verification Script
Tests that all Green List dependencies are installed and importable.
"""

import sys

def verify_phase1():
    """Verify Phase 1 foundation dependencies."""
    print("=" * 60)
    print("MAH-NDSCM v2.0 Phase 1 Verification")
    print("=" * 60)
    
    tests = []
    
    # Test 1: PyTorch Geometric
    try:
        import torch_geometric as pyg
        from torch_geometric.data import Data
        print(f"✅ PyTorch Geometric {pyg.__version__} (MIT License)")
        tests.append(True)
    except Exception as e:
        print(f"❌ PyTorch Geometric failed: {e}")
        tests.append(False)
    
    # Test 2: TorchDyn
    try:
        import torchdyn
        from torchdyn.models import NeuralODE
        print(f"✅ TorchDyn {torchdyn.__version__} (Apache 2.0)")
        tests.append(True)
    except Exception as e:
        print(f"❌ TorchDyn failed: {e}")
        tests.append(False)
    
    # Test 3: gCastle
    try:
        import castle
        from castle.algorithms import NOTEARS
        print(f"✅ gCastle {castle.__version__} (Apache 2.0)")
        tests.append(True)
    except Exception as e:
        print(f"❌ gCastle failed: {e}")
        tests.append(False)
    
    # Test 4: DoWhy
    try:
        import dowhy
        from dowhy import CausalModel
        print(f"✅ DoWhy {dowhy.__version__} (MIT)")
        tests.append(True)
    except Exception as e:
        print(f"❌ DoWhy failed: {e}")
        tests.append(False)
    
    # Test 5: LangGraph
    try:
        from langgraph.graph import StateGraph
        print("✅ LangGraph 1.0.5+ (MIT)")
        tests.append(True)
    except Exception as e:
        print(f"❌ LangGraph failed: {e}")
        tests.append(False)
    
    # Test 6: Qdrant
    try:
        from qdrant_client import QdrantClient
        print("✅ Qdrant Client 1.16.2+ (Apache 2.0)")
        tests.append(True)
    except Exception as e:
        print(f"❌ Qdrant failed: {e}")
        tests.append(False)
    
    # Test 7: Existing System Compatibility
    try:
        import torch
        import torchdiffeq
        import streamlit
        print(f"✅ Existing N-DSCM dependencies intact")
        tests.append(True)
    except Exception as e:
        print(f"❌ N-DSCM compatibility broken: {e}")
        tests.append(False)
    
    print("=" * 60)
    passed = sum(tests)
    total = len(tests)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 Phase 1 COMPLETE - All systems green!")
        print("\nNext Steps:")
        print("  - Phase 2: Graph Modernization (PyTorch Geometric integration)")
        print("  - Create branch: git checkout -b mah-v2-phase2")
        return 0
    else:
        print("⚠️  Some tests failed. Review output above.")
        return 1

if __name__ == "__main__":
    sys.exit(verify_phase1())
