"""
Refiner Agent - Hyperparameter Adjustment
Adjusts discovery parameters when Critic rejects.
"""

from typing import Dict
from src.agents.state import MAHState

class RefinerAgent:
    """
    Adjusts hyperparameters when validation fails.
    
    Role: Parameter tuning to improve structure quality
    Output: Modifies discovery engine parameters, resets workflow
    """
    
    def __init__(self, discovery_engine):
        self.discovery = discovery_engine
        self.refinement_count = 0
        self.max_refinements = 3
    
    def __call__(self, state: MAHState) -> MAHState:
        """
        LangGraph node execution.
        
        Args:
            state: Current MAH state
        
        Returns:
            Updated state with adjusted parameters
        """
        print(f"🔧 [Refiner] Adjusting parameters (attempt {self.refinement_count + 1}/{self.max_refinements})...")
        
        self.refinement_count += 1
        
        if self.refinement_count >= self.max_refinements:
            print("🔧 [Refiner] Max refinements reached - accepting current structure")
            state['refinement_needed'] = False
            state['stop_reason'] = "max_refinements_reached"
        else:
            # Adjust NOTEARS lambda (increase sparsity)
            old_lambda = self.discovery.lambda_1
            self.discovery.lambda_1 *= 1.5
            print(f"🔧 [Refiner] Increased sparsity: λ {old_lambda:.3f} → {self.discovery.lambda_1:.3f}")
            
            # Reset to discoverer
            state['workflow_stage'] = 'discover'
        
        state['last_agent'] = 'refiner'
        
        return state
    
    def reset(self):
        """Reset refinement counter for new workflow run."""
        self.refinement_count = 0
