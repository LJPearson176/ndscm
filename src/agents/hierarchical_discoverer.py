"""
Enhanced Discoverer Agent with Hierarchical Pooling
Learns both micro and macro causal structures.
"""

from typing import Dict, Tuple
import torch
import numpy as np
from src.discovery.notears_engine import CausalDiscoveryEngine
from src.graph.pyg_adapter import PyGAdapter
from src.graph.hierarchical_pooling import HierarchicalPooling
from src.agents.state import MAHState
from torch_geometric.data import Data

class HierarchicalDiscovererAgent:
    """
    Discovers causal structure at multiple scales.
    
    Workflow:
        1. Learn micro-level DAG using NOTEARS
        2. Pool to macro level using SAGPool
        3. Learn macro-level DAG
        4. Store both in state
    """
    
    def __init__(self, discovery_engine: CausalDiscoveryEngine, 
                 pooling_ratio: float = 0.2):
        self.discovery = discovery_engine
        self.pooling = HierarchicalPooling(in_channels=4, ratio=pooling_ratio)
    
    def __call__(self, state: MAHState) -> MAHState:
        """
        LangGraph node execution with hierarchical discovery.
        
        Args:
            state: Current MAH state
        
        Returns:
            Updated state with both micro and macro graphs
        """
        print(f"🔬 [Hierarchical Discoverer] Learning multi-scale structure...")
        
        # Learn micro-level structure
        if state.get('historical_data') is not None and len(state['historical_data']) > 100:
            micro_adj = self.discovery.learn_structure(
                state['historical_data'],
                state['node_names']
            )
        else:
            # Cold start: use zeros
            micro_adj = np.zeros((len(state['node_names']), len(state['node_names'])))
        
        # Convert to PyG
        node_features = state.get('ode_state', torch.randn(len(state['node_names']), 4))
        micro_adj_torch = torch.tensor(micro_adj, dtype=torch.float32)
        micro_data = PyGAdapter.to_pyg(micro_adj_torch, node_features, threshold=0.1)
        
        # Pool to macro level
        macro_data, perm, score = self.pooling(micro_data)
        
        # Update state with both scales
        state['current_graph'] = micro_data  # Keep micro as primary
        state['macro_graph'] = macro_data
        state['pooling_indices'] = perm
        state['pooling_scores'] = score
        state['adjacency_matrix'] = micro_adj_torch
        state['last_agent'] = 'hierarchical_discoverer'
        state['workflow_stage'] = 'discover'
        
        print(f"🔬 [Hierarchical Discoverer] Micro: {micro_data.edge_index.size(1)} edges")
        print(f"🔬 [Hierarchical Discoverer] Macro: {macro_data.edge_index.size(1)} edges ({macro_data.x.size(0)} super-nodes)")
        
        return state
