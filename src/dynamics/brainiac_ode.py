"""
brainiac_ode.py
---------------
The Physics Engine of the Universal Intelligence.
Implements a State-Dependent Regime Switching Neural ODE.

Dynamics:
    dZ/dt = f_static(Z) + (Gate(Control) * f_volatile(Z))

    - f_static: The standard causal physics (e.g., Copper -> Bitcoin).
    - Gate: A 0-1 switch triggered by Geopolitical/Risk nodes.
    - f_volatile: The physics of crisis (Correlation breakdown).
"""

import torch
import torch.nn as nn
# gracefully handle missing torchdiffeq for now -> actually user asked for it, we rely on check command
try:
    from torchdiffeq import odeint
except ImportError:
    # Fallback or pass, but the code provided explicitly uses it. 
    # The run_command before this will attempt install.
    pass

class RegimeGate(nn.Module):
    """
    Monitors Control Nodes (Geopolitics) and outputs a scalar 'Panic Level' (0 to 1).
    """
    def __init__(self, control_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(control_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # Output 0 (Calm) to 1 (Panic)
        )
        
    def forward(self, x_control):
        return self.net(x_control)

class BrainiacODE(nn.Module):
    def __init__(self, num_nodes, control_indices, adj_matrix):
        super().__init__()
        self.num_nodes = num_nodes
        self.control_indices = control_indices # List of ints
        self.non_control_indices = [i for i in range(num_nodes) if i not in control_indices]
        self.adj_matrix = adj_matrix 
        
        control_dim = len(control_indices)
        
        # 1. The "Peace-Time" Physics (Standard Causal Graph)
        self.f_static = nn.Sequential(
            nn.Linear(num_nodes, 128),
            nn.Tanh(),
            nn.Linear(128, num_nodes)
        )
        
        # 2. The "War-Time" Physics (Crisis Dynamics)
        self.f_volatile = nn.Sequential(
            nn.Linear(num_nodes, 64),
            nn.ELU(), 
            nn.Linear(64, num_nodes)
        )
        
        # 3. The Watchman (Geopolitical Monitor)
        # If no control nodes, we create a dummy gate that always outputs 0
        if control_dim > 0:
            self.gate = RegimeGate(control_dim)
        else:
            self.gate = None
        
    def forward(self, t, z):
        """
        z: (Batch, Num_Nodes)
        """
        # 1. Calculate Regime Intensity
        if self.gate and len(self.control_indices) > 0:
            z_control = z[:, self.control_indices]
            panic_level = self.gate(z_control)
        else:
            panic_level = 0.0
        
        # 2. Compute Base Physics
        d_static = self.f_static(z)
        
        # 3. Compute Crisis Physics
        d_volatile = self.f_volatile(z)
        
        # 4. Fuse: dZ/dt = Static + (Panic * Volatile)
        d_z = d_static + (panic_level * d_volatile)
        
        # 5. Enforce Exogenous Control (dControl/dt = 0)
        # We want the User's slider values to remain fixed during the trajectory
        # unless we model internal geopolitical dynamics (which we don't yet).
        # We create a mask where Control nodes have 0 dynamics.
        mask = torch.ones_like(d_z)
        mask[:, self.control_indices] = 0
        
        return d_z * mask
