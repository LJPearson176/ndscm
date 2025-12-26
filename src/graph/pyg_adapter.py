"""
PyTorch Geometric Adapter for N-DSCM
Bridges legacy adjacency matrix representation with PyG Data objects.
"""

import torch
from torch_geometric.data import Data
from typing import Dict, List, Tuple, Optional
import numpy as np

class PyGAdapter:
    """
    Converts between N-DSCM's adjacency matrix format and PyTorch Geometric.
    
    Legacy Format:
        - adjacency: torch.Tensor [N, N] - Dense adjacency matrix
        - node_features: torch.Tensor [N, D] - Node feature matrix
    
    PyG Format:
        - Data object with edge_index [2, E], x [N, D], edge_attr [E, A]
    """
    
    @staticmethod
    def to_pyg(adjacency: torch.Tensor, 
               node_features: torch.Tensor,
               threshold: float = 0.1) -> Data:
        """
        Convert dense adjacency matrix to PyG Data object.
        
        Args:
            adjacency: [N, N] dense adjacency matrix
            node_features: [N, D] node feature matrix
            threshold: Edges below this weight are pruned
        
        Returns:
            PyG Data object with sparse edge representation
        """
        # Find edges above threshold
        edge_mask = (adjacency.abs() > threshold)
        edge_index = edge_mask.nonzero(as_tuple=False).t()  # [2, E]
        
        # Extract edge weights
        edge_attr = adjacency[edge_mask].unsqueeze(-1)  # [E, 1]
        
        # Create PyG Data object
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=adjacency.size(0)
        )
        
        return data
    
    @staticmethod
    def from_pyg(data: Data, num_nodes: Optional[int] = None) -> torch.Tensor:
        """
        Convert PyG Data back to dense adjacency matrix.
        
        Args:
            data: PyG Data object
            num_nodes: Override for number of nodes (if different from data.num_nodes)
        
        Returns:
            Dense adjacency matrix [N, N]
        """
        N = num_nodes or data.num_nodes
        adjacency = torch.zeros(N, N, device=data.edge_index.device)
        
        # Fill adjacency matrix from edge_index
        row, col = data.edge_index
        if data.edge_attr is not None:
            adjacency[row, col] = data.edge_attr.squeeze(-1)
        else:
            adjacency[row, col] = 1.0  # Unweighted edges
        
        return adjacency
    
    @staticmethod
    def validate_equivalence(adjacency: torch.Tensor,
                            node_features: torch.Tensor,
                            threshold: float = 0.1) -> bool:
        """
        Verify round-trip conversion preserves information.
        
        Returns:
            True if to_pyg(A) -> from_pyg() recovers original A
        """
        # Convert to PyG and back
        data = PyGAdapter.to_pyg(adjacency, node_features, threshold)
        reconstructed = PyGAdapter.from_pyg(data, adjacency.size(0))
        
        # Compare (accounting for threshold pruning)
        diff = (adjacency.abs() > threshold).float() * (adjacency - reconstructed).abs()
        max_error = diff.max().item()
        
        return max_error < 1e-5


class CausalGraphPyG:
    """
    PyG-native representation of the causal graph.
    Designed as a drop-in replacement for manual adjacency handling.
    """
    
    def __init__(self, node_names: List[str], node_dim: int = 1):
        """
        Args:
            node_names: List of semantic node names (e.g., ["CPI", "Gas", ...])
            node_dim: Dimensionality of node features
        """
        self.node_names = node_names
        self.num_nodes = len(node_names)
        self.node_dim = node_dim
        
        # Create node name to index mapping
        self.node_to_idx = {name: idx for idx, name in enumerate(node_names)}
        
        # Initialize empty graph
        self.data = Data(
            x=torch.zeros(self.num_nodes, node_dim),
            edge_index=torch.empty(2, 0, dtype=torch.long),
            edge_attr=torch.empty(0, 1),
            num_nodes=self.num_nodes
        )
    
    def add_edge(self, source: str, target: str, weight: float):
        """Add or update a causal edge."""
        src_idx = self.node_to_idx[source]
        tgt_idx = self.node_to_idx[target]
        
        # Check if edge exists
        existing_mask = (
            (self.data.edge_index[0] == src_idx) & 
            (self.data.edge_index[1] == tgt_idx)
        )
        
        if existing_mask.any():
            # Update existing edge
            edge_idx = existing_mask.nonzero(as_tuple=True)[0][0]
            self.data.edge_attr[edge_idx] = weight
        else:
            # Add new edge
            new_edge = torch.tensor([[src_idx], [tgt_idx]], dtype=torch.long)
            self.data.edge_index = torch.cat([self.data.edge_index, new_edge], dim=1)
            self.data.edge_attr = torch.cat([
                self.data.edge_attr,
                torch.tensor([[weight]])
            ])
    
    def update_node_features(self, features: torch.Tensor):
        """Update node feature matrix."""
        assert features.shape == (self.num_nodes, self.node_dim)
        self.data.x = features
    
    def to_dense(self) -> torch.Tensor:
        """Convert to dense adjacency matrix for legacy compatibility."""
        return PyGAdapter.from_pyg(self.data, self.num_nodes)
    
    @classmethod
    def from_dense(cls, adjacency: torch.Tensor, 
                   node_names: List[str],
                   node_features: Optional[torch.Tensor] = None,
                   threshold: float = 0.1):
        """Create from legacy dense adjacency matrix."""
        graph = cls(node_names, node_dim=node_features.size(1) if node_features is not None else 1)
        
        if node_features is not None:
            graph.update_node_features(node_features)
        
        # Convert adjacency to edges
        graph.data = PyGAdapter.to_pyg(adjacency, graph.data.x, threshold)
        
        return graph


# Example usage for migration
if __name__ == "__main__":
    # Test legacy -> PyG conversion
    N = 50
    adjacency_legacy = torch.randn(N, N) * 0.1
    adjacency_legacy = (adjacency_legacy + adjacency_legacy.t()) / 2  # Symmetrize
    node_features = torch.randn(N, 4)
    
    # Convert to PyG
    data = PyGAdapter.to_pyg(adjacency_legacy, node_features, threshold=0.05)
    print(f"Dense graph: {N}x{N} = {N*N} entries")
    print(f"Sparse graph: {data.edge_index.size(1)} edges")
    print(f"Compression: {100 * (1 - data.edge_index.size(1)/(N*N)):.1f}%")
    
    # Validate round-trip
    is_valid = PyGAdapter.validate_equivalence(adjacency_legacy, node_features, threshold=0.05)
    print(f"Round-trip valid: {is_valid}")
