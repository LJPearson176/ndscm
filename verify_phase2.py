
import sys
import torch

def verify_phase2():
    print('='*60)
    print('MAH-NDSCM v2.0 Phase 2 Verification')
    print('='*60)
    tests = []
    
    # Test 1
    try:
        from src.graph.pyg_adapter import PyGAdapter
        N = 50
        adj = torch.randn(N, N) * 0.1
        feat = torch.randn(N, 4)
        data = PyGAdapter.to_pyg(adj, feat, threshold=0.05)
        print(f'✅ PyG Adapter: {N*N} → {data.edge_index.size(1)} edges')
        tests.append(True)
    except Exception as e:
        print(f'❌ PyG Adapter failed: {e}')
        tests.append(False)
    
    # Test 2
    try:
        from src.graph.pyg_ode import PyGODEFunc
        from torch_geometric.data import Data
        ode = PyGODEFunc(4, 16)
        x = torch.randn(10, 4)
        ei = torch.randint(0, 10, (2, 20))
        ea = torch.randn(20, 1)
        data = Data(x=x, edge_index=ei, edge_attr=ea)
        dz = ode(torch.tensor([0.0]), data)
        print(f'✅ PyGODEFunc: {dz.shape}')
        tests.append(True)
    except Exception as e:
        print(f'❌ PyGODEFunc failed: {e}')
        tests.append(False)
    
    # Test 3
    try:
        from src.graph.pyg_ode import DualModeODE
        model = DualModeODE(4, 10, use_pyg=False)
        z = torch.randn(10, 4)
        dz = model(torch.tensor([0.0]), z, None)
        print(f'✅ DualModeODE: {dz.shape}')
        tests.append(True)
    except Exception as e:
        print(f'❌ DualModeODE failed: {e}')
        tests.append(False)
    
    print('='*60)
    print(f'Results: {sum(tests)}/{len(tests)} tests passed')
    if sum(tests) == len(tests):
        print('🎉 Phase 2 COMPLETE!')
        return 0
    return 1

if __name__ == '__main__':
    sys.exit(verify_phase2())
