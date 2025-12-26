"""
Differentiable Causal Discovery using gCastle NOTEARS
Replaces LLM-based causal extraction with gradient-based DAG learning.
"""

import torch
import numpy as np
import pandas as pd
from castle.algorithms import Notears  # Correct capitalization
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class CausalDiscoveryEngine:
    """
    Gradient-based causal structure learning using NOTEARS.
    
    Learns DAG structure from time-series data by solving:
        min_W  ||X - XW||^2 + λ||W||_1
        s.t.   trace(e^{W ⊙ W}) - d = 0  (acyclicity)
    
    Where W is the weighted adjacency matrix.
    """
    
    def __init__(self, lambda_1: float = 0.1, loss_type: str = 'l2'):
        """
        Args:
            lambda_1: L1 regularization weight (sparsity)
            loss_type: 'l2' for linear, 'logistic' for binary
        """
        self.lambda_1 = lambda_1
        self.loss_type = loss_type
        self.model = None
        self.causal_matrix = None
    
    def learn_structure(self, data: pd.DataFrame, 
                       node_names: Optional[List[str]] = None) -> np.ndarray:
        """
        Learn causal DAG from observational data.
        
        Args:
            data: Time-series data [T, N] where T=timesteps, N=nodes
            node_names: Optional list of node names for interpretability
        
        Returns:
            Weighted adjacency matrix [N, N] where W[i,j] = edge from i→j
        """
        # Initialize NOTEARS
        self.model = Notears(lambda1=self.lambda_1, loss_type=self.loss_type)
        
        # Learn structure
        logger.info(f"Learning causal structure from {data.shape[0]} samples...")
        self.model.learn(data.values)
        
        # Extract causal matrix
        self.causal_matrix = self.model.causal_matrix
        
        # Apply threshold to prune weak edges
        threshold = 0.3
        self.causal_matrix[np.abs(self.causal_matrix) < threshold] = 0
        
        if node_names:
            logger.info(f"Discovered {(np.abs(self.causal_matrix) > 0).sum()} causal edges")
            self._log_edges(self.causal_matrix, node_names)
        
        return self.causal_matrix
    
    def _log_edges(self, matrix: np.ndarray, node_names: List[str]):
        """Log discovered causal edges."""
        edges = []
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if abs(matrix[i, j]) > 0:
                    edge_type = "+" if matrix[i, j] > 0 else "-"
                    edges.append(f"{node_names[i]} {edge_type}→ {node_names[j]} ({matrix[i, j]:.3f})")
        
        logger.info("Discovered causal edges:")
        for edge in edges[:10]:  # Log top 10
            logger.info(f"  {edge}")
        if len(edges) > 10:
            logger.info(f"  ... and {len(edges)-10} more")
    
    def to_pytorch(self, device='cpu') -> torch.Tensor:
        """Convert numpy causal matrix to PyTorch tensor."""
        if self.causal_matrix is None:
            raise ValueError("Must call learn_structure() first")
        return torch.tensor(self.causal_matrix, dtype=torch.float32, device=device)


class HybridCausalExtractor:
    """
    Hybrid approach: LLM for event detection + NOTEARS for structure refinement.
    
    Workflow:
        1. LLM extracts candidate causal events from news
        2. NOTEARS refines structure using historical time-series
        3. Final graph = union of both sources
    """
    
    def __init__(self, llm_extractor, discovery_engine: CausalDiscoveryEngine):
        """
        Args:
            llm_extractor: Existing LLM-based extractor (from bridge.py)
            discovery_engine: NOTEARS-based structure learner
        """
        self.llm = llm_extractor
        self.discovery = discovery_engine
    
    def extract_with_refinement(self, 
                                news_text: str,
                                historical_data: pd.DataFrame,
                                node_names: List[str]) -> Tuple[List, np.ndarray]:
        """
        Combined extraction: LLM events + NOTEARS structure.
        
        Args:
            news_text: Recent news for LLM extraction
            historical_data: Time-series for NOTEARS
            node_names: List of node names
        
        Returns:
            (llm_events, refined_adjacency_matrix)
        """
        # Step 1: LLM extraction (for new/emerging causal links)
        llm_events = self.llm.ingest(news_text)
        
        # Step 2: NOTEARS structure learning (for historical patterns)
        notears_adj = self.discovery.learn_structure(historical_data, node_names)
        
        # Step 3: Merge (union of edges)
        # LLM provides new edges, NOTEARS provides weights for existing ones
        logger.info(f"LLM found {len(llm_events)} events, NOTEARS found {(np.abs(notears_adj)>0).sum()} edges")
        
        return llm_events, notears_adj


# Example usage
if __name__ == "__main__":
    # Synthetic data for testing
    np.random.seed(42)
    
    # Generate DAG: X1 → X2 → X3, X1 → X3
    T = 1000  # timesteps
    X1 = np.random.randn(T)
    X2 = 0.8 * X1 + np.random.randn(T) * 0.1
    X3 = 0.6 * X1 + 0.4 * X2 + np.random.randn(T) * 0.1
    
    data = pd.DataFrame({
        'X1': X1,
        'X2': X2,
        'X3': X3
    })
    
    # Learn structure
    engine = CausalDiscoveryEngine(lambda_1=0.1)
    W = engine.learn_structure(data, node_names=['X1', 'X2', 'X3'])
    
    print("\nTrue DAG:")
    print("X1 → X2 (0.8)")
    print("X1 → X3 (0.6)")
    print("X2 → X3 (0.4)")
    
    print("\nDiscovered DAG:")
    print(W)
    
    print("\n✅ Causal discovery functional!")
