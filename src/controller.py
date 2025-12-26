import torch
from typing import List, Dict
from .bridge import SemanticIngestor, CausalEvent

class GraphEntropyProbe:
    """
    Monitors the uncertainty (entropy/variance) of the causal graph.
    """
    @staticmethod
    def calculate_node_entropy(trajectories: torch.Tensor) -> torch.Tensor:
        """
        Calculates epistemic uncertainty per node based on Monte Carlo variance.
        
        Args:
            trajectories: [Time, MC_Samples, Nodes, Dim]
            
        Returns:
            uncertainty_scores: [Nodes]
        """
        # Variance across MC dimension (dim 1)
        variance = torch.var(trajectories, dim=1) # [Time, Nodes, Dim]
        
        # Sum variance over Time and Dimensions
        # This gives a scalar 'instability score' for each node over the horizon
        node_uncertainty = torch.sum(variance, dim=[0, 2])
        
        return node_uncertainty

class EpistemicController:
    """
    The 'Active Inference' Agent.
    Detects high uncertainty and generates search queries to resolve it.
    """
    def __init__(self, ingestor: SemanticIngestor, ontology: Dict[str, int]):
        self.ingestor = ingestor
        self.ontology = ontology
        self.rev_ontology = {v: k for k, v in ontology.items()}
        
    def scan_for_uncertainty(self, trajectories: torch.Tensor) -> int:
        """
        Scans trajectories and returns the index of the most unstable node.
        """
        scores = GraphEntropyProbe.calculate_node_entropy(trajectories)
        max_idx = torch.argmax(scores).item()
        
        # Log scores for debug
        # for i, score in enumerate(scores):
        #     name = self.rev_ontology.get(i, f"Node_{i}")
        #     print(f"Node {name}: {score.item():.4f}")
            
        return max_idx

    def generate_queries(self, node_name: str) -> List[str]:
        """
        Generates search queries to resolve uncertainty.
        Uses LLM if available via Ingestor.
        """
        # Context Trace: could be recent events or history
        context = "High entropy detected in Monte Carlo simulation."
        return self.ingestor.llm.generate_inquiry(node_name, context)

    def resolve_uncertainty(self, node_idx: int) -> List[CausalEvent]:
        """
        Executes the Active Inference loop for the target node.
        1. Generate Query.
        2. Search (Serper/Wiki).
        3. Parse Events.
        
        Returns found CausalEvents.
        """
        node_name = self.rev_ontology.get(node_idx, f"Node_{node_idx}")
        print(f"[Epistemic Controller] ⚠️ High Entropy Alert! Node '{node_name}' is unstable.")
        
        queries = self.generate_queries(node_name)
        
        found_events = []
        for q in queries:
            print(f"[Epistemic Controller] 🔍 Active Search: '{q}'")
            events = self.ingestor.fetch_live_events(q)
            if events:
                found_events.extend(events)
                
        if found_events:
            print(f"[Epistemic Controller] ✅ Resolved! Found {len(found_events)} new causal factors.")
        else:
            print(f"[Epistemic Controller] ❌ Search yielded no new causal mechanisms.")
            
        return found_events
