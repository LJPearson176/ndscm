"""
Discoverer Agent - Causal Structure Learning
Learns/updates the causal graph using NOTEARS + LLM events.
"""

from typing import Dict
import torch
import numpy as np
from src.discovery.notears_engine import CausalDiscoveryEngine, HybridCausalExtractor
from src.graph.pyg_adapter import PyGAdapter
from src.agents.state import MAHState

class DiscovererAgent:
    """
    Discovers causal structure from data.
    
    Role: Structure learning via NOTEARS + LLM fusion
    Output: Updates current_graph with learned DAG
    """
    
    def __init__(self, discovery_engine: CausalDiscoveryEngine, llm_extractor):
        self.discovery = discovery_engine
        self.llm = llm_extractor
        self.hybrid = HybridCausalExtractor(llm_extractor, discovery_engine)
    
    def __call__(self, state: MAHState) -> MAHState:
        """
        LangGraph node execution.
        
        Args:
            state: Current MAH state
        
        Returns:
            Updated state with discovered causal graph
        """
        print(f"🔬 [Discoverer] Learning causal structure...")
        
        # Hybrid extraction: LLM + NOTEARS
        if state.get('historical_data') is not None and len(state['historical_data']) > 100:
            # Use NOTEARS on historical data
            llm_events, notears_adj = self.hybrid.extract_with_refinement(
                state['recent_news'],
                state['historical_data'],
                state['node_names']
            )
        else:
            # Fallback: LLM only (for cold start)
            print("🔬 [Discoverer] Insufficient data for NOTEARS, using LLM only")
            llm_events = self.llm.ingest(state['recent_news'])
            notears_adj = np.zeros((len(state['node_names']), len(state['node_names'])))
        
        # Convert to PyG Data
        node_features = state.get('ode_state', torch.randn(len(state['node_names']), 4))
        adjacency_torch = torch.tensor(notears_adj, dtype=torch.float32)
        
        pyg_data = PyGAdapter.to_pyg(adjacency_torch, node_features, threshold=0.1)
        
        # Update state
        state['current_graph'] = pyg_data
        state['adjacency_matrix'] = adjacency_torch
        state['last_agent'] = 'discoverer'
        state['workflow_stage'] = 'discover'
        
        edge_count = pyg_data.edge_index.size(1)
        print(f"🔬 [Discoverer] Discovered {edge_count} causal edges")
        
        return state
