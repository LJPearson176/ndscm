import torch
from torch.utils.data import Dataset
import numpy as np

class SyntheticODELab:
    """
    Generates ground-truth trajectories from known coupled ODEs.
    Acts as a 'Causal Lab' for Amortized Discovery.
    """
    @staticmethod
    def get_linear_coupled_ode(num_samples: int = 100, seq_len: int = 5, latent_dim: int = 16):
        """
        Generates a simplified dataset where node dynamics are coupled linearly if an edge exists.
        
        System:
        dX_i/dt = -0.1 * X_i + \sum_{j \in PA(i)} W_{ij} * X_j
        
        Args:
            num_samples: Number of trajectories
            seq_len: Number of nodes in the graph (variables)
            latent_dim: Dimension of each node's state
        """
        # Ground Truth Adjacency (Upper Triangular DAG for simplicity)
        adjacency = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        
        # Initial Conditions
        z0 = torch.randn(num_samples, seq_len, latent_dim)
        
        # Time points (irregularly sampled for demonstration)
        t_span = torch.sort(torch.rand(20) * 5.0)[0] 
        t_span = torch.cat([torch.tensor([0.]), t_span]) # Always start at 0
        
        # Integrate (Euler for data generation)
        trajectories = [z0]
        z_curr = z0
        
        # Coupling weights (fixed for this "Lab" instance)
        coupling_strength = 0.5
        
        for i in range(1, len(t_span)):
            dt = t_span[i] - t_span[i-1]
            
            # Dynamics
            # 1. Decay
            decay = -0.1 * z_curr
            
            # 2. Coupling (Parents impacting Children)
            # We want: X_child += W * X_parent
            # Shape check: [Batch, Seq, Dim]
            # We broadcast Adjacency: [Seq, Seq]
            
            # Interaction: [Batch, Seq_child, Dim] = sum_parent (Adj[parent, child] * z[batch, parent, dim])
            # But Adj is usually [Parent, Child] (Directed Edge from P to C)
            # If Adj[i, j] = 1, then i causes j.
            
            # Let's map parents to children
            # z_parents: [Batch, Seq, Dim]
            # interactions = z @ Adj (if z is [Batch, 1, Seq]?) - No, dimensions per node.
            
            # Easier loop for clarity in ground truth generation
            coupling = torch.zeros_like(z_curr)
            for child in range(seq_len):
                parents = torch.where(adjacency[:, child] > 0)[0]
                if len(parents) > 0:
                    # Sum of parent states
                    parent_states = z_curr[:, parents, :].sum(dim=1) # [Batch, Dim]
                    coupling[:, child, :] = coupling_strength * parent_states
            
            dz = (decay + coupling) * dt
            z_next = z_curr + dz
            
            trajectories.append(z_next)
            z_curr = z_next
            
        # Stack time dimension: [Time, Batch, Seq, Dim]
        full_traj = torch.stack(trajectories)
        
        # Rearrange to [Batch, Time, Seq, Dim] for Dataset
        full_traj = full_traj.permute(1, 0, 2, 3)
        
        return full_traj, t_span, adjacency

class TimeSeriesDataset(Dataset):
    """
    Handles tuples of (Time, LatentState).
    """
    def __init__(self, trajectories: torch.Tensor, t_span: torch.Tensor):
        self.data = trajectories
        self.time = t_span
        
    def __len__(self):
        return self.data.size(0)
    
    def __getitem__(self, idx):
        return self.time, self.data[idx]
