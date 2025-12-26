"""
Phase 6 Verification: Event-Driven Hybrid Dynamics
Tests intervention system and vector memory.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import torch
from src.dynamics.hybrid_ode import HybridODE, InterventionEvent
from src.memory.crisis_memory import CrisisMemory

def test_phase6():
    """Test Phase 6 event-driven dynamics."""
    print("="*60)
    print("MAH-NDSCM Phase 6 Verification")
    print("="*60)
    
    tests = []
    
    # Test 1: Hybrid ODE with interventions
    try:
        num_nodes, node_dim = 10, 4
        model = HybridODE(node_dim, num_nodes)
        
        z0 = torch.randn(num_nodes, node_dim) * 2.0
        t_span = torch.linspace(0, 5, 25)
        
        trajectory, events = model.solve_with_events(z0, t_span, max_interventions=2)
        
        if len(events) > 0 and trajectory.shape[0] == len(t_span):
            print(f"✅ HybridODE: {len(events)} interventions triggered")
            tests.append(True)
        else:
            print(f"❌ HybridODE: no interventions or wrong shape")
            tests.append(False)
    except Exception as e:
        print(f"❌ HybridODE failed: {e}")
        tests.append(False)
    
    # Test 2: Event detection
    try:
        unstable_state = torch.randn(num_nodes, node_dim) * 3.0
        trigger, urgency = model.detector.should_intervene(unstable_state)
        
        if trigger and 0 <= urgency <= 1:
            print(f"✅ EventDetector: triggered (urgency={urgency:.2f})")
            tests.append(True)
        else:
            print(f"❌ EventDetector: no trigger or bad urgency")
            tests.append(False)
    except Exception as e:
        print(f"❌ EventDetector failed: {e}")
        tests.append(False)
    
    # Test 3: Qdrant vector memory
    try:
        memory = CrisisMemory(vector_dim=64, use_memory=True)
        
        # Store a crisis
        event = InterventionEvent(
            time=1.0,
            type="test_intervention",
            magnitude=0.5,
            target_nodes=[0, 1],
            description="Test crisis"
        )
        state_before = torch.randn(10, 4) * 2
        state_after = torch.randn(10, 4)
        
        point_id = memory.store_crisis(event, state_before, state_after)
        
        # Recall similar
        similar = memory.recall_similar_crises(state_before, top_k=1)
        
        if len(similar) > 0 and similar[0][1] > 0.5:  # Similarity score > 0.5
            print(f"✅ CrisisMemory: stored and recalled (score={similar[0][1]:.2f})")
            tests.append(True)
        else:
            print(f"❌ CrisisMemory: recall failed")
            tests.append(False)
    except Exception as e:
        print(f"❌ CrisisMemory failed: {e}")
        tests.append(False)
    
    # Test 4: Intervention agent
    try:
        delta = model.agent(z0, urgency=0.8)
        
        if delta.shape == z0.shape and delta.abs().max() < 1.0:
            print(f"✅ InterventionAgent: Δz mean={delta.abs().mean():.4f}")
            tests.append(True)
        else:
            print(f"❌ InterventionAgent: wrong shape or unbounded")
            tests.append(False)
    except Exception as e:
        print(f"❌ InterventionAgent failed: {e}")
        tests.append(False)
    
    print("="*60)
    passed, total = sum(tests), len(tests)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 Phase 6 COMPLETE - Event-driven dynamics functional!")
        print("\nCapabilities:")
        print("  - Discrete agent interventions during ODEs")
        print("  - Crisis detection with learned thresholds")
        print("  - Vector memory for past crisis recall")
        print("  - Hybrid continuous-discrete evolution")
        return 0
    else:
        print("⚠️  Some tests failed.")
        return 1

if __name__ == "__main__":
    sys.exit(test_phase6())
