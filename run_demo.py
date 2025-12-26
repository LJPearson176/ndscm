import torch
import os
import sys

# Ensure src is in path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.dynamics import NeuralDSCM
from src.schema import LatentState
from src.policy import PolicyIntegrator

def run_demo():
    print("Initializing N-DSCM Demo...")
    
    # Parameters
    BATCH_SIZE = 2
    SEQ_LEN = 5 # Number of nodes in the causal graph
    LATENT_DIM = 16
    NUM_HEADS = 4
    
    # 1. Initialize Model
    model = NeuralDSCM(LATENT_DIM, NUM_HEADS)
    print("Model initialized.")
    
    # 2. Create Dummy Data (Latent State Z_t)
    z0 = torch.randn(BATCH_SIZE, SEQ_LEN, LATENT_DIM)
    print(f"Initial State Shape: {z0.shape}")
    
    # 3. Simulate Forward Dynamics (Integration)
    # Check if odeint is available (it might not be installed in this env)
    try:
        import torchdiffeq
        t_span = torch.linspace(0., 1., steps=10)
        print("Simulating trajectory over t=[0, 1]...")
        trajectory = model.solve(z0, t_span, method='euler')
        print(f"Trajectory Shape: {trajectory.shape}") # [Time, Batch, Seq, Dim]
    except ImportError:
        print("torchdiffeq not found. Running single forward step instead.")
        dz_dt = model(0., z0)
        print(f"dZ/dt Shape: {dz_dt.shape}")

    # 4. Policy Intervention
    policy = PolicyIntegrator(action_dim=4, latent_dim=LATENT_DIM)
    action = torch.randn(BATCH_SIZE, 4)
    
    z_policy = policy.inject_policy(z0, action)
    print(f"State with Policy Token Shape: {z_policy.shape}") # Expect Seq_Len + 1
    
    print("Demo completed successfully.")

if __name__ == "__main__":
    run_demo()
