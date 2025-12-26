import torch
from src.dynamics import NeuralDSCM
from src.policy import PolicyIntegrator
from src.validation_policy import PolicyFidelityProbe

def run_sde_demo():
    print("Initializing SDE & Policy Demo...")
    
    LATENT_DIM = 8
    SEQ_LEN = 3
    BATCH_SIZE = 2
    
    # 1. Model Support for SDE
    model = NeuralDSCM(LATENT_DIM, num_heads=2)
    z0 = torch.randn(BATCH_SIZE, SEQ_LEN, LATENT_DIM)
    t_span = torch.linspace(0., 1., 5)
    
    print("Running Stochastic Integration (SDE)...")
    try:
        traj_sde = model.solve(z0, t_span, method='sde')
        print(f"SDE Trajectory Shape: {traj_sde.shape}")
    except ImportError as e:
        print(f"Skipping SDE run: {e}")
    except Exception as e:
        print(f"SDE Run Failed: {e}")
        
    # 2. Policy Fidelity Check
    print("Checking Policy Interventional Fidelity...")
    policy = PolicyIntegrator(action_dim=4, latent_dim=LATENT_DIM)
    action = torch.randn(BATCH_SIZE, 4)
    
    diversity = PolicyFidelityProbe.measure_branching_divergence(
        model, policy, z0, t_span, action
    )
    
    print(f"Branching Divergence over time: {diversity}")
    print("If divergence > 0 (after t=0), the action is effectively changing the world model.")

if __name__ == "__main__":
    run_sde_demo()
