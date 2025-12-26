"""
Multi-Agent State Definition for MAH-NDSCM v2.0
Shared blackboard for agent collaboration.
"""

from typing import TypedDict, List, Dict, Any, Optional
from dataclasses import dataclass
import torch
from torch_geometric.data import Data
import pandas as pd

class MAHState(TypedDict):
    """
    Shared state for Multi-Agent Hierarchical system.
    
    This blackboard is passed between agents in the LangGraph workflow.
    Each agent reads from and writes to this state.
    """
    # Graph Structure
    current_graph: Data  # PyG Data object with learned structure
    adjacency_matrix: torch.Tensor  # Dense adjacency for legacy compatibility
    node_names: List[str]  # Semantic node names
    
    # ODE State
    ode_state: torch.Tensor  # Current system state [N, D]
    ode_trajectory: Optional[torch.Tensor]  # Full trajectory if simulated [T, N, D]
    simulation_time: float  # Current simulation time
    
    # Data
    historical_data: pd.DataFrame  # Time-series for NOTEARS
    recent_news: str  # Latest news text for LLM extraction
    
    # Journal & Memory
    journal_entries: List[Dict]  # Experiment log
    hypotheses: List[str]  # Current hypotheses being tested
    
    # Agent Metadata
    iteration: int  # Current cycle iteration
    last_agent: str  # Name of agent that last modified state
    workflow_stage: str  # Current stage: observe/discover/simulate/critique/refine
    
    # Decisions & Control
    refinement_needed: bool  # True if Critic rejects, triggers loop
    confidence_score: float  # Critic's confidence in current structure
    stop_reason: Optional[str]  # Why workflow terminated (if applicable)


@dataclass
class AgentConfig:
    """Configuration for individual agents."""
    name: str
    description: str
    llm_model: str = "gemini-2.0-flash-exp"
    temperature: float = 0.7
    max_retries: int = 3
