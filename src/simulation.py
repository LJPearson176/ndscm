import torch
import torch.nn as nn
from typing import List, Tuple
from .dynamics import NeuralDSCM
from .bridge import CausalEvent, SemanticIngestor
from .surgery import GraphSurgeon
from .journal import EpistemicJournal

class RippleEngine:
    """
    The 'Event-Driven Causal Twinning' Engine.
    Orchestrates the loop: News -> Bridge -> Surgery -> Dynamics -> Impact.
    """
    def __init__(self, model: NeuralDSCM, ingestor: SemanticIngestor, journal: EpistemicJournal = None):
        self.model = model
        self.ingestor = ingestor
        self.journal = journal
        
    def propagate_shockwave(self, z0: torch.Tensor, event: CausalEvent, steps: int = 10, num_mc_sims: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simulates the downstream impact of an event.
        
        Args:
            z0: Initial State [Batch, Nodes, Dim]
            event: The triggering event.
            steps: Number of time steps to simulate.
            num_mc_sims: Number of Monte Carlo parallel universes.
            
        Returns:
            mean_traj: Average trajectory [Time, Batch, Nodes, Dim]
            std_traj: Uncertainty [Time, Batch, Nodes, Dim]
        """
        # 1. Surgery: Apply Intervention (Do-Operator)
        z_perturbed = GraphSurgeon.apply_intervention(z0, event, self.ingestor)
        
        # 2. Surgery: Rewiring? (Optional, if event implies new mechanism)
        forced_attn = GraphSurgeon.suggest_rewiring(
             z0.shape[1], 
             self.model.causal_transformer.num_heads, # Access heads config
             event, 
             self.ingestor
        )
        
        # 3. Monte Carlo Simulation
        # Expand batch for MC sims if batch=1
        if z_perturbed.size(0) == 1:
            z_mc = z_perturbed.repeat(num_mc_sims, 1, 1) # [MC, Nodes, Dim]
        else:
            z_mc = z_perturbed # Assume provided batch is meant for MC or separate
            
        # Add noise to initial state for epistemic uncertainty
        z_mc = z_mc + torch.randn_like(z_mc) * 0.05
        
        # Patch model for rewiring if needed
        # We use the same hack as Turing Test: modify attribute locally?
        # Or better: construct a transient forward? 
        # dynamics.py now supports forced_attn check.
        if forced_attn is not None:
            # Broadcast mask to match MC batch size if needed
            self.model.forced_attn_signal = forced_attn.repeat(z_mc.size(0), 1, 1, 1)
        
        t_span = torch.linspace(0, 1, steps)
        
        # Run Dynamics
        # Output: [Time, MC, Nodes, Dim]
        traj_mc = self.model.solve(z_mc, t_span, method='euler')
        
        # Cleanup
        if forced_attn is not None:
             self.model.forced_attn_signal = None
             
        # 4. Aggregate
        mean_traj = traj_mc.mean(dim=1, keepdim=True) # Average over MC dimension
        std_traj = traj_mc.std(dim=1, keepdim=True)
        
        # 5. Cognitive Journaling
        if self.journal:
            # We log the impact on the Target Node of the event
            # Mapping target node string to index
            target_idx = self.ingestor.ontology.get(event.target_node, 0) # Fallback to 0
            self.journal.log_simulation(event, mean_traj, std_traj, target_idx)
        
        return mean_traj, std_traj
