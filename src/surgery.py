import torch
from .bridge import CausalEvent, SemanticIngestor
import torch.nn.functional as F

class GraphSurgeon:
    """
    Performs 'Graph Surgery' on the N-DSCM based on CausalEvents.
    Handles 'Do-Operator' Interventions and Topological Rewiring.
    """
    
    @staticmethod
    def apply_intervention(z_state: torch.Tensor, event: CausalEvent, ingestor: SemanticIngestor) -> torch.Tensor:
        """
        Applies a 'do(X=v)' intervention to the latent state z.
        
        Args:
           z_state: [Batch, Nodes, Latent_Dim]
           event: CausalEvent triggering the change.
           ingestor: To map node names to indices.
           
        Returns:
           Modified z_state (In-place or new tensor)
        """
        target_idx = ingestor.get_index(event.target_node)
        if target_idx == -1:
            print(f"Warning: Target node '{event.target_node}' not found in ontology.")
            return z_state
        
        z_new = z_state.clone()
        
        # Magnitude is 0..1. We assume Latent State is normalized roughly -1..1 or 0..1?
        # Let's assume a perturbation model: Z_new = Z_old - Magnitude (Inhibitory) or + Magnitude (Excitatory)
        # Note: In real N-DSCM, Z is a vector. Magnitude is scalar. 
        # We perturb the magnitude of the vector or all components? 
        # Simple Logic: Add/Sub magnitude to the first component (Amplitude) or all.
        
        perturbation = event.magnitude
        if event.interaction_type == "Inhibitory":
            perturbation = -perturbation
            
        z_new[:, target_idx, :] += perturbation
        
        return z_new

    @staticmethod
    def suggest_rewiring(num_nodes: int, num_heads: int, event: CausalEvent, ingestor: SemanticIngestor):
        """
        Creates a 'Forced Attention' mask to represent a NEW Causal Edge.
        Example: Sanctions -> Tech_Exports.
        
        Returns:
            forced_attn: [1, Heads, Nodes, Nodes] or None
        """
        src_idx = ingestor.get_index(event.source_node)
        tgt_idx = ingestor.get_index(event.target_node)
        
        if src_idx == -1 or tgt_idx == -1:
            return None
            
        # Create a mask that enforces Src -> Tgt
        # We assume 1 batch size for mask generation, broadcast later
        forced_attn = torch.zeros(1, num_heads, num_nodes, num_nodes)
        
        # Identity
        for i in range(num_nodes):
             forced_attn[:, :, i, i] = 0.5
             
        # New Edge
        forced_attn[:, :, tgt_idx, src_idx] = 1.0 # Strong causal link
        
        # Normalize
        forced_attn = forced_attn / forced_attn.sum(dim=-1, keepdim=True)
        
        return forced_attn
