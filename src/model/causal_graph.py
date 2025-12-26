"""
Causal Graph Integration Module
Loads discovered NOTEARS adjacency matrix for MAH-NDSCM simulation.
"""

import numpy as np
import torch
import json
from pathlib import Path

class CausalGraphLoader:
    """
    Loads and manages discovered causal graphs for the MAH-NDSCM system.
    """
    
    def __init__(self, graph_path='data/processed/causal_graphs/notears_49node.npy'):
        self.graph_path = graph_path
        self.adjacency_matrix = None
        self.node_names = None
        self.metadata = None
        
        self.load_graph()
    
    def load_graph(self):
        """Load causal graph from disk."""
        try:
            # Load adjacency matrix
            self.adjacency_matrix = np.load(self.graph_path)
            
            # Load metadata
            metadata_path = str(Path(self.graph_path).with_suffix('')) + '_metadata.json'
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            
            self.node_names = self.metadata.get('node_names', [])
            
            print(f"✅ Loaded causal graph: {self.adjacency_matrix.shape}")
            print(f"   Nodes: {len(self.node_names)}")
            print(f"   Edges: {self.metadata.get('num_edges', 0)}")
            
        except FileNotFoundError:
            print(f"⚠️  No causal graph found at {self.graph_path}")
            print("   Using identity matrix (no causal structure)")
            # Fallback: identity matrix (no edges)
            self.adjacency_matrix = np.eye(49)
            self.node_names = [f"Node_{i}" for i in range(49)]
    
    def get_torch_adjacency(self, device='cpu'):
        """Convert adjacency matrix to PyTorch tensor."""
        return torch.tensor(self.adjacency_matrix, dtype=torch.float32, device=device)
    
    def get_sparse_edges(self, threshold=0.3):
        """
        Get sparse edge list (source, target, weight) for efficient processing.
        
        Returns:
            List of (source_idx, target_idx, weight) tuples
        """
        edges = []
        for i in range(self.adjacency_matrix.shape[0]):
            for j in range(self.adjacency_matrix.shape[1]):
                weight = self.adjacency_matrix[i, j]
                if abs(weight) > threshold and i != j:
                    edges.append((i, j, weight))
        return edges
    
    def node_name_to_idx(self, name):
        """Convert node name to index."""
        if name in self.node_names:
            return self.node_names.index(name)
        return None
    
    def get_causal_parents(self, node_idx, threshold=0.3):
        """
        Get all nodes that causally influence the given node.
        
        Args:
            node_idx: Index of target node
            threshold: Minimum edge weight
        
        Returns:
            List of (parent_idx, weight) tuples
        """
        parents = []
        for i in range(self.adjacency_matrix.shape[0]):
            weight = self.adjacency_matrix[i, node_idx]
            if abs(weight) > threshold and i != node_idx:
                parents.append((i, weight))
        return parents
    
    def get_causal_children(self, node_idx, threshold=0.3):
        """
        Get all nodes causally influenced by the given node.
        
        Args:
            node_idx: Index of source node
            threshold: Minimum edge weight
        
        Returns:
            List of (child_idx, weight) tuples
        """
        children = []
        for j in range(self.adjacency_matrix.shape[1]):
            weight = self.adjacency_matrix[node_idx, j]
            if abs(weight) > threshold and node_idx != j:
                children.append((j, weight))
        return children


# Singleton instance
_global_causal_graph = None

def get_causal_graph():
    """Get global causal graph instance."""
    global _global_causal_graph
    if _global_causal_graph is None:
        _global_causal_graph = CausalGraphLoader()
    return _global_causal_graph


if __name__ == "__main__":
    # Test loading
    graph = CausalGraphLoader()
    
    print("\nTesting causal graph loader...")
    print(f"Matrix shape: {graph.adjacency_matrix.shape}")
    print(f"Nodes: {graph.node_names[:10]}...")
    
    # Test specific relationships
    if 'Copper' in graph.node_names and 'Bitcoin' in graph.node_names:
        copper_idx = graph.node_name_to_idx('Copper')
        bitcoin_idx = graph.node_name_to_idx('Bitcoin')
        
        weight = graph.adjacency_matrix[copper_idx, bitcoin_idx]
        print(f"\nCopper → Bitcoin: {weight:.3f}")
        
        # Get Bitcoin's causal parents
        parents = graph.get_causal_parents(bitcoin_idx)
        print(f"\nBitcoin's causal parents:")
        for idx, w in parents[:5]:
            print(f"  {graph.node_names[idx]} ({w:+.3f})")
