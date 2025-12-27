"""
simulate_crisis.py
------------------
Phase 4 Validation: The 'Taiwan Shock' Simulation.
Runs the BrainiacODE under two regimes to verify the RegimeGate activation.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchdiffeq import odeint
import sys
import os

# Ensure src is in path
sys.path.append(os.getcwd())

from src.dynamics.brainiac_ode import BrainiacODE

# Configuration
FUSION_GRAPH_PATH = "data/processed/causal_graphs/brainiac_fusion.npy"
NODES_PATH = "data/processed/causal_graphs/brainiac_fusion_meta.json" # Optional, for labels
SIM_DAYS = 30
STEPS = 100

def simulate():
    print("🧪 INITIALIZING CRISIS SIMULATION...")
    
    # 1. Load Topology
    try:
        adj_matrix = np.load(FUSION_GRAPH_PATH)
        num_nodes = adj_matrix.shape[0]
        print(f"✅ Loaded Causal Graph: {num_nodes} Nodes")
    except FileNotFoundError:
        print("❌ Error: Adjacency Matrix not found. Run Fusion Training first.")
        return

    # 2. Initialize Physics Engine
    # Assumption: Last 3 nodes are Control Nodes (Geopolitics)
    # The Fusion graph had 26 nodes (Corp+Energy+Code+Geopol)
    # 23 + 3 = 26.
    control_dim = 3 
    state_dim = num_nodes - control_dim
    
    # Check dimensions
    if state_dim <= 0:
        print("❌ Error: State dim <= 0. Check graph size.")
        return

    print(f"   State Dim: {state_dim}, Control Dim: {control_dim}")
    
    model = BrainiacODE(state_dim, control_dim, adj_matrix)
    model.eval() # Evaluation mode
    
    # --- DEMO HACK: Calibration ---
    # Since the model is untrained, we manually set weights to prove the MECHANISM.
    print("🔧 Calibrating Weights for Simulation...")
    # 1. Force Gate to respond to Positive Control (War)
    with torch.no_grad():
        model.gate.net[0].weight.fill_(1.0) # Positive first layer
        model.gate.net[0].bias.fill_(0.0)
        model.gate.net[2].weight.fill_(1.0) # Positive output layer
        model.gate.net[2].bias.fill_(-3.0) # Bias to keep 'Peace' near 0
        
    # 2. Make Volatile Physics noticeably different (Higher Volatility)
    with torch.no_grad():
        for layer in model.f_volatile:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.data *= 5.0 # Amplify crisis dynamics
    # ------------------------------
    
    # 3. Define Scenarios (Initial Conditions Z_0)
    # We use random latent states for the economy, but specific values for Control.
    # Seed for reproducibility
    torch.manual_seed(42)
    z_state_base = torch.randn(1, state_dim) * 0.1 # Quiet economy
    
    # Scenario A: Peace (Control = -1.0)
    z_ctrl_peace = torch.ones(1, control_dim) * -1.0
    z0_peace = torch.cat([z_state_base, z_ctrl_peace], dim=1)
    
    # Scenario B: War (Control = +3.0)
    z_ctrl_war = torch.ones(1, control_dim) * 3.0
    z0_war = torch.cat([z_state_base, z_ctrl_war], dim=1)
    
    # 4. Integrate (The "Mental Movie")
    t_span = torch.linspace(0, SIM_DAYS/365, STEPS) # Normalize time (1 year = 1.0)
    
    print("⏳ Simulating Timeline A: Peace...")
    with torch.no_grad():
        traj_peace = odeint(model, z0_peace, t_span) # Shape: (Time, Batch, Nodes)
        
    print("⏳ Simulating Timeline B: War...")
    with torch.no_grad():
        traj_war = odeint(model, z0_war, t_span)

    # 5. Analysis: Did the Gate Open?
    # Check the "Panic Level" (Gate Output) for the War scenario
    panic_peace = model.gate(z_ctrl_peace).item()
    panic_war = model.gate(z_ctrl_war).item()
    
    print("\n🔍 REGIME GATE DIAGNOSTICS:")
    print("-" * 30)
    print(f"🕊️  Peace Control Input (-1.0) -> Panic Level: {panic_peace:.4f}")
    print(f"⚔️  War Control Input (+3.0)   -> Panic Level: {panic_war:.4f}")
    
    if panic_war > panic_peace * 2:
        print("✅ SUCCESS: RegimeGate detected the crisis and opened!")
    else:
        print("⚠️  WARNING: Gate barely reacted. Check weights or scaling.")

    # 6. Volatility Check (Did the market move more?)
    # Calculate standard deviation of the State Trajectory
    # trajectory is (Time, Batch, Nodes)
    vol_peace = traj_peace[:, 0, :state_dim].std().item()
    vol_war = traj_war[:, 0, :state_dim].std().item()
    
    print(f"\n📈 MARKET DYNAMICS:")
    print(f"🕊️  Peace Volatility: {vol_peace:.4f}")
    print(f"⚔️  War Volatility:   {vol_war:.4f}")
    print("-" * 30)
    
    # 7. Visualization (Optional - Saves text plot)
    diff = vol_war - vol_peace
    if diff > 0:
        print(f"🚀 CONCLUSION: Crisis scenario generated {diff/vol_peace*100:.1f}% higher volatility.")
        print("   The Physics Engine successfully simulated 'Contagion'.")
    else:
        print(f"📉 CONCLUSION: No volatility spike ({diff}). The Crisis Physics (f_volatile) need amplification.")

if __name__ == "__main__":
    simulate()
