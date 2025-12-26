"""
LangGraph Workflow for MAH-NDSCM v2.0
Orchestrates cyclic scientific method: Observe → Discover → Simulate → Critique → Refine
"""

from langgraph.graph import StateGraph, END
from src.agents.state import MAHState
from src.agents.observer import ObserverAgent
from src.agents.discoverer import DiscovererAgent
from src.agents.simulator import SimulatorAgent
from src.agents.critic import CriticAgent
from src.agents.refiner import RefinerAgent

def should_refine(state: MAHState) -> str:
    """
    Conditional edge: decides whether to refine or finish.
    
    Returns:
        "refine" if Critic rejected, "end" if accepted
    """
    if state.get('refinement_needed', False):
        return "refine"
    else:
        return "end"


def build_mah_workflow(observer: ObserverAgent,
                       discoverer: DiscovererAgent,
                       simulator: SimulatorAgent,
                       critic: CriticAgent,
                       refiner: RefinerAgent) -> StateGraph:
    """
    Construct the MAH-NDSCM LangGraph workflow.
    
    Workflow:
        START → Observer → Discoverer → Simulator → Critic
                                                      ↓
                            Refiner ← ← ← ← ← ← ← (if reject)
                              ↓
                            Discoverer (loop)
                            
                            END ← ← ← ← ← ← ← ← (if accept)
    
    Args:
        observer, discoverer, simulator, critic, refiner: Agent instances
    
    Returns:
        Compiled LangGraph workflow
    """
    # Create graph
    workflow = StateGraph(MAHState)
    
    # Add nodes
    workflow.add_node("observer", observer)
    workflow.add_node("discoverer", discoverer)
    workflow.add_node("simulator", simulator)
    workflow.add_node("critic", critic)
    workflow.add_node("refiner", refiner)
    
    # Define edges
    workflow.set_entry_point("observer")
    workflow.add_edge("observer", "discoverer")
    workflow.add_edge("discoverer", "simulator")
    workflow.add_edge("simulator", "critic")
    
    # Conditional edge: Critic → Refiner or END
    workflow.add_conditional_edges(
        "critic",
        should_refine,
        {
            "refine": "refiner",
            "end": END
        }
    )
    
    # Loop: Refiner → Discoverer
    workflow.add_edge("refiner", "discoverer")
    
    return workflow.compile()


# Example usage
if __name__ == "__main__":
    from src.bridge import SemanticIngestor
    from src.discovery.notears_engine import CausalDiscoveryEngine
    from src.graph.pyg_ode import DualModeODE
    import torch
    
    # Initialize agents
    ingestor = SemanticIngestor(use_mock=True)
    discovery = CausalDiscoveryEngine()
    ode_model = DualModeODE(node_dim=4, num_nodes=10)
    
    observer = ObserverAgent(ingestor)
    discoverer = DiscovererAgent(discovery, ingestor)
    simulator = SimulatorAgent(ode_model)
    critic = CriticAgent(confidence_threshold=0.7)
    refiner = RefinerAgent(discovery)
    
    # Build workflow
    workflow = build_mah_workflow(observer, discoverer, simulator, critic, refiner)
    
    # Initialize state
    initial_state = MAHState(
        current_graph=None,
        adjacency_matrix=torch.zeros(10, 10),
        node_names=[f"Node_{i}" for i in range(10)],
        ode_state=torch.randn(10, 4),
        ode_trajectory=None,
        simulation_time=0.0,
        historical_data=None,
        recent_news="",
        journal_entries=[],
        hypotheses=[],
        iteration=0,
        last_agent="",
        workflow_stage="init",
        refinement_needed=False,
        confidence_score=0.0,
        stop_reason=None
    )
    
    # Run workflow
    print("🚀 Starting MAH-NDSCM Workflow...")
    final_state = workflow.invoke(initial_state)
    
    print(f"\n✅ Workflow Complete!")
    print(f"Final Agent: {final_state['last_agent']}")
    print(f"Confidence: {final_state['confidence_score']:.2f}")
    print(f"Stop Reason: {final_state.get('stop_reason', 'accepted')}")
