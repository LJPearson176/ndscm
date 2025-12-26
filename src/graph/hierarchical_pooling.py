"""
Hierarchical Graph Pooling for MAH-NDSCM v2.0
Implements micro→macro node aggregation using SAGPool.
"""

import torch
import torch.nn as nn
from torch_geometric.nn import SAGPooling, global_mean_pool
from torch_geometric.data import Data, Batch
from typing import Tuple, Optional

class HierarchicalPooling(nn.Module):
    """
    Multi-scale graph pooling using Self-Attention Graph Pooling (SAGPool).
    
    Aggregates micro-level nodes (individual indicators) into macro-level
    super-nodes (economic sectors).
    
    Example:
        Micro: [CPI, Gas, Oil, Coal, ...]  (50 nodes)
        Macro: [Energy, Inflation, ...]     (10 super-nodes)
    """
    
    def __init__(self, in_channels: int, ratio: float = 0.2):
        """
        Args:
            in_channels: Node feature dimension
            ratio: Pooling ratio (0.2 = keep top 20% nodes as macro)
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.ratio = ratio
        
        # SAGPool layer - learns which nodes to keep
        self.pool = SAGPooling(in_channels, ratio=ratio)
        
        # GNN for micro-level processing before pooling
        self.micro_gnn = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, in_channels)
        )
        
        # GNN for macro-level processing after pooling
        self.macro_gnn = nn.Sequential(
            nn.Linear(in_channels, 64),
            nn.ReLU(),
            nn.Linear(64, in_channels)
        )
    
    def forward(self, data: Data) -> Tuple[Data, torch.Tensor, torch.Tensor]:
        """
        Pool graph from micro to macro level.
        
        Args:
            data: PyG Data object with micro-level graph
        
        Returns:
            (macro_data, pooling_indices, pooling_scores)
            - macro_data: Pooled graph Data object
            - pooling_indices: Which micro nodes were kept
            - pooling_scores: Attention scores for each node
        """
        # Process at micro level
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        x_micro = self.micro_gnn(x)
        
        # Pool to macro level using SAGPool
        x_macro, edge_index_macro, edge_attr_macro, batch_macro, perm, score = self.pool(
            x_micro, edge_index, batch=batch
        )
        
        # Process at macro level
        x_macro = self.macro_gnn(x_macro)
        
        # Create macro Data object
        macro_data = Data(
            x=x_macro,
            edge_index=edge_index_macro,
            batch=batch_macro
        )
        
        return macro_data, perm, score
    
    def unpool(self, x_macro: torch.Tensor, perm: torch.Tensor, 
               num_micro_nodes: int) -> torch.Tensor:
        """
        Reverse pooling: distribute macro features back to micro nodes.
        
        Args:
            x_macro: Macro node features [N_macro, D]
            perm: Pooling indices from forward pass
            num_micro_nodes: Original number of micro nodes
        
        Returns:
            Unpooled features [N_micro, D]
        """
        # Create empty tensor for micro nodes
        x_micro = torch.zeros(num_micro_nodes, x_macro.size(1), 
                             device=x_macro.device, dtype=x_macro.dtype)
        
        # Fill in values for nodes that were kept
        x_micro[perm] = x_macro
        
        # For nodes that were pooled away, use nearest neighbor interpolation
        # (in practice, you'd use more sophisticated unpooling)
        
        return x_micro


class MultiScaleODE(nn.Module):
    """
    Hierarchical ODE that solves dynamics at both micro and macro scales.
    
    Enforces consistency: aggregated micro dynamics ≈ macro dynamics
    """
    
    def __init__(self, node_dim: int, num_micro_nodes: int, pool_ratio: float = 0.2):
        """
        Args:
            node_dim: Feature dimension per node
            num_micro_nodes: Number of micro-level nodes
            pool_ratio: Fraction of nodes to keep at macro level
        """
        super().__init__()
        
        self.node_dim = node_dim
        self.num_micro_nodes = num_micro_nodes
        self.num_macro_nodes = int(num_micro_nodes * pool_ratio)
        
        # Hierarchical pooling
        self.pooling = HierarchicalPooling(node_dim, ratio=pool_ratio)
        
        # Micro-level ODE function
        self.micro_ode = nn.Sequential(
            nn.Linear(node_dim, 64),
            nn.ReLU(),
            nn.Linear(64, node_dim)
        )
        
        # Macro-level ODE function
        self.macro_ode = nn.Sequential(
            nn.Linear(node_dim, 64),
            nn.ReLU(),
            nn.Linear(64, node_dim)
        )
    
    def forward(self, t: torch.Tensor, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Solve ODE at both micro and macro scales.
        
        Args:
            t: Time
            data: PyG Data with micro-level graph
        
        Returns:
            (dz_micro, dz_macro) - derivatives at both scales
        """
        # Micro-level dynamics
        dz_micro = self.micro_ode(data.x)
        
        # Pool to macro level
        macro_data, perm, score = self.pooling(data)
        
        # Macro-level dynamics
        dz_macro = self.macro_ode(macro_data.x)
        
        return dz_micro, dz_macro
    
    def consistency_loss(self, z_micro: torch.Tensor, z_macro: torch.Tensor,
                        perm: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute consistency loss: aggregated micro ≈ macro
        
        Args:
            z_micro: Micro node features
            z_macro: Macro node features
            perm: Pooling indices
            batch: Batch assignment (if using batched graphs)
        
        Returns:
            Consistency loss scalar
        """
        # Aggregate micro features to macro level
        if batch is None:
            batch = torch.zeros(z_micro.size(0), dtype=torch.long, device=z_micro.device)
        
        # Mean pooling of micro nodes to match macro
        z_micro_aggregated = global_mean_pool(z_micro, batch)
        
        # Compare with actual macro features
        loss = torch.nn.functional.mse_loss(z_micro_aggregated, z_macro.mean(dim=0, keepdim=True))
        
        return loss


# Example usage
if __name__ == "__main__":
    # Create synthetic micro graph
    num_micro = 50
    node_dim = 4
    
    x_micro = torch.randn(num_micro, node_dim)
    edge_index = torch.randint(0, num_micro, (2, 150))
    
    data = Data(x=x_micro, edge_index=edge_index)
    
    # Create multi-scale model
    model = MultiScaleODE(node_dim, num_micro, pool_ratio=0.2)
    
    # Forward pass
    dz_micro, dz_macro = model(torch.tensor([0.0]), data)
    
    print(f"✅ Micro dynamics: {dz_micro.shape}")
    print(f"✅ Macro dynamics: {dz_macro.shape}")
    print(f"✅ Compression: {num_micro} → {dz_macro.size(0)} nodes")
    
    # Consistency loss
    macro_data, perm, score = model.pooling(data)
    loss = model.consistency_loss(x_micro, macro_data.x, perm)
    print(f"✅ Consistency loss: {loss.item():.6f}")
