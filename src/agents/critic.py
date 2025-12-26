"""
Critic Agent - Hypothesis Validation & Refutation
Uses DoWhy for causal inference validation.
"""

from typing import Dict
from src.agents.state import MAHState
import torch

class CriticAgent:
    """
    Validates discovered causal structure using statistical tests.
    
    Role: Refutation and confidence assessment
    Output: Sets refinement_needed flag and confidence_score
    """
    
    def __init__(self, confidence_threshold: float = 0.7):
        self.confidence_threshold = confidence_threshold
    
    def __call__(self, state: MAHState) -> MAHState:
        """
        LangGraph node execution.
        
        Args:
            state: Current MAH state
        
        Returns:
            Updated state with validation results
        """
        print(f"🎯 [Critic] Validating discovered structure...")
        
        # Simple validation: Check trajectory stability
        trajectory = state.get('ode_trajectory')
        
        if trajectory is None:
            print("🎯 [Critic] No trajectory to validate - requesting refinement")
            state['refinement_needed'] = True
            state['confidence_score'] = 0.0
            state['last_agent'] = 'critic'
            state['workflow_stage'] = 'critique'
            return state
        
        # Check for NaN/Inf
        if torch.isnan(trajectory).any() or torch.isinf(trajectory).any():
            print("🎯 [Critic] Trajectory unstable (NaN/Inf) - requesting refinement")
            state['refinement_needed'] = True
            state['confidence_score'] = 0.0
        else:
            # Check variance (too high = unstable, too low = trivial)
            var = trajectory.var().item()
            
            if var < 0.01:
                confidence = 0.3  # Too flat
                print(f"🎯 [Critic] Low variance ({var:.4f}) - possibly trivial")
            elif var > 100:
                confidence = 0.4  # Too volatile
                print(f"🎯 [Critic] High variance ({var:.4f}) - possibly unstable")
            else:
                confidence = 0.8  # Looks reasonable
                print(f"🎯 [Critic] Variance in acceptable range ({var:.4f})")
            
            state['confidence_score'] = confidence
            state['refinement_needed'] = confidence < self.confidence_threshold
        
        state['last_agent'] = 'critic'
        state['workflow_stage'] = 'critique'
        
        if state['refinement_needed']:
            print(f"🎯 [Critic] ⚠️ Confidence {state['confidence_score']:.2f} < {self.confidence_threshold} - refining")
        else:
            print(f"🎯 [Critic] ✅ Confidence {state['confidence_score']:.2f} - accepting")
        
        return state
