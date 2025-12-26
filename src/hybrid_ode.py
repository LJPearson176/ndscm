"""
Event-Driven Hybrid Dynamics for MAH-NDSCM v2.0
Implements agent interventions as discrete events during continuous ODE evolution.
"""

import torch
import torch.nn as nn
from torchdiffeq import odeint
from typing import Callable, Tuple, List, Optional
from dataclasses import dataclass

@dataclass
class InterventionEvent:
    """
    Represents a discrete intervention event.
    
    Example: Central bank rate cut, emergency stimulus, supply shock
    """
    time: float  # When intervention occurs
    type: str  # "rate_cut", "stimulus", "shock", etc.
    magnitude: float  # Intervention strength
    target_nodes: List[int]  # Which nodes are affected
    description: str = ""


class EventDetector(nn.Module):
    """
    Detects when interventions should trigger during ODE evolution.
    
    Uses learned thresholds on system state to determine crisis points.
    """
    
    def __init__(self, node_dim: int, threshold: float = 2.0):
        """
        Args:
            node_dim: Dimension of node features
            threshold: Volatility threshold for triggering interventions
        """
        super().__init__()
        self.threshold = threshold
        
        # Learn state-dependent threshold
        self.threshold_net = nn.Sequential(
            nn.Linear(node_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def should_intervene(self, z: torch.Tensor) -> Tuple[bool, float]:
        """
        Check if intervention is needed.
        
        Args:
            z: Current system state [N, D]
        
        Returns:
            (trigger, urgency_score)
        """
        # Compute volatility
        volatility = z.std().item()
        
        # Compute learned threshold
        z_mean = z.mean(dim=0, keepdim=True)
        learned_threshold = self.threshold_net(z_mean).item()
        
        # Trigger if volatility exceeds threshold
        trigger = volatility > (self.threshold * learned_threshold)
        urgency = min(volatility / (self.threshold * learned_threshold + 1e-6), 1.0)
        
        return trigger, urgency


class InterventionAgent(nn.Module):
    """
    Decides how to intervene when crisis detected.
    
    Outputs: discrete jump vector to apply to state
    """
    
    def __init__(self, node_dim: int, num_nodes: int):
        super().__init__()
        
        self.node_dim = node_dim
        self.num_nodes = num_nodes
        
        # Policy network: state → intervention
        self.policy = nn.Sequential(
            nn.Linear(num_nodes * node_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_nodes * node_dim),
            nn.Tanh()  # Bounded intervention
        )
    
    def forward(self, z: torch.Tensor, urgency: float) -> torch.Tensor:
        """
        Compute intervention vector.
        
        Args:
            z: Current state [N, D]
            urgency: How severe the crisis (0-1)
        
        Returns:
            Intervention delta [N, D]
        """
        # Flatten state
        z_flat = z.flatten()
        
        # Compute base intervention
        delta = self.policy(z_flat).reshape(z.shape)
        
        # Scale by urgency
        delta = delta * urgency * 0.1  # Keep interventions small
        
        return delta


class HybridODE(nn.Module):
    """
    ODE with discrete intervention events.
    
    Combines:
    - Continuous dynamics (Neural ODE)
    - Discrete interventions (Agent actions)
    """
    
    def __init__(self, node_dim: int, num_nodes: int):
        super().__init__()
        
        # Continuous dynamics
        self.ode_func = nn.Sequential(
            nn.Linear(node_dim, 64),
            nn.ReLU(),
            nn.Linear(64, node_dim)
        )
        
        # Event detection and intervention
        self.detector = EventDetector(node_dim)
        self.agent = InterventionAgent(node_dim, num_nodes)
        
        # Intervention history
        self.intervention_log: List[InterventionEvent] = []
    
    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Continuous ODE dynamics.
        
        Args:
            t: Time
            z: State [N, D]
        
        Returns:
            dz/dt
        """
        return self.ode_func(z)
    
    def solve_with_events(self, z0: torch.Tensor, t_span: torch.Tensor,
                          max_interventions: int = 5) -> Tuple[torch.Tensor, List[InterventionEvent]]:
        """
        Solve ODE with intervention events.
        
        Args:
            z0: Initial state [N, D]
            t_span: Time points to evaluate
            max_interventions: Max number of interventions allowed
        
        Returns:
            (trajectory, intervention_log)
        """
        self.intervention_log = []
        
        current_z = z0
        trajectory = [z0]
        current_t = 0.0
        intervention_count = 0
        
        for i in range(len(t_span) - 1):
            t_start = t_span[i]
            t_end = t_span[i + 1]
            
            # Solve ODE segment
            segment = odeint(
                lambda t, z: self.forward(t, z),
                current_z,
                torch.tensor([t_start, t_end]),
                method='euler'
            )
            
            # Check for intervention trigger
            trigger, urgency = self.detector.should_intervene(segment[-1])
            
            if trigger and intervention_count < max_interventions:
                # Apply intervention
                delta = self.agent(segment[-1], urgency)
                current_z = segment[-1] + delta
                
                # Log intervention
                event = InterventionEvent(
                    time=t_end.item(),
                    type="crisis_response",
                    magnitude=delta.abs().mean().item(),
                    target_nodes=list(range(z0.size(0))),
                    description=f"Intervention at t={t_end.item():.2f}, urgency={urgency:.2f}"
                )
                self.intervention_log.append(event)
                intervention_count += 1
                
                print(f"⚡ Intervention {intervention_count}: t={t_end.item():.2f}, Δz={delta.abs().mean().item():.4f}")
            else:
                current_z = segment[-1]
            
            trajectory.append(current_z)
        
        return torch.stack(trajectory), self.intervention_log


# Example usage
if __name__ == "__main__":
    torch.manual_seed(42)
    
    # Setup
    num_nodes = 10
    node_dim = 4
    
    # Create hybrid ODE
    model = HybridODE(node_dim, num_nodes)
    
    # Initial state (intentionally unstable to trigger interventions)
    z0 = torch.randn(num_nodes, node_dim) * 2.0
    
    # Time span
    t_span = torch.linspace(0, 10, 50)
    
    # Solve with events
    print("🚀 Solving hybrid ODE with interventions...")
    trajectory, events = model.solve_with_events(z0, t_span, max_interventions=3)
    
    print(f"\n✅ Trajectory shape: {trajectory.shape}")
    print(f"✅ Number of interventions: {len(events)}")
    
    for i, event in enumerate(events, 1):
        print(f"  {i}. {event.description}")
    
    # Check stability
    final_variance = trajectory[-1].var().item()
    print(f"✅ Final variance: {final_variance:.4f}")
    
    print("\n🎉 Phase 6 event-driven dynamics functional!")
