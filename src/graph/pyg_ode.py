"""
PyG-Compatible Neural ODE - Fixed Version
Corrected dimension handling for edge_attr and simplified dense mode.
"""

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing
from typing import Optional

class PyGODEFunc(MessagePassing):
    """Graph Neural ODE using PyG message passing."""
    
    def __init__(self, node_dim: int, hidden_dim: int = 64):
        super().__init__(aggr='add')
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        
        # Message MLP
        self.message_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Update MLP
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim)
        )
    
    def forward(self, t: torch.Tensor, data: Data) -> torch.Tensor:
        """ODE forward pass."""
        z = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr if data.edge_attr is not None else torch.ones(edge_index.size(1), 1, device=z.device)
        
        # Propagate
        out = self.propagate(edge_index, x=z, edge_attr=edge_attr)
        
        # Update
        out = self.update_mlp(torch.cat([z, out], dim=-1))
        return out
    
    def message(self, x_i, x_j, edge_attr):
        """Construct messages."""
        # Ensure edge_attr is [E, 1]
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(1)
        
        # Concat [x_i, x_j, edge_attr] = [E, 2D+1]
        msg = torch.cat([x_i, x_j, edge_attr], dim=-1)
        return self.message_mlp(msg)


class DualModeODE(nn.Module):
    """Dual-mode ODE: dense or PyG sparse."""
    
    def __init__(self, node_dim: int, num_nodes: int, hidden_dim: int = 64, use_pyg: bool = False):
        super().__init__()
        self.node_dim = node_dim
        self.num_nodes = num_nodes
        self.use_pyg = use_pyg
        
        # Dense mode - simple MLP
        self.dense_mlp = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, node_dim)
        )
        
        # PyG mode
        self.pyg_func = PyGODEFunc(node_dim, hidden_dim)
    
    def forward(self, t: torch.Tensor, z: torch.Tensor, data: Optional[Data] = None) -> torch.Tensor:
        """Forward pass."""
        if self.use_pyg:
            assert data is not None, "PyG mode requires Data object"
            return self.pyg_func(t, data)
        else:
            return self.dense_mlp(z)
    
    def to_pyg_mode(self):
        self.use_pyg = True
    
    def to_dense_mode(self):
        self.use_pyg = False
