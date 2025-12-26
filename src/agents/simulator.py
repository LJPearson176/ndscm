"""
Simulator Agent - Neural ODE Execution
Runs forward simulation using discovered causal graph.
"""

from typing import Dict
import torch
from torchdiffeq import odeint
from src.graph.pyg_ode import DualModeODE
from src.agents.state import MAHState

class SimulatorAgent:
    """
    Simulates system dynamics using Neural ODE.
    
    Role: Forward prediction using learned causal graph
    Output: Updates ode_trajectory with predicted future states
    """
    
    def __init__(self, ode_model: DualModeODE, simulation_steps: int = 50):
        self.ode_model = ode_model
        self.simulation_steps = simulation_steps
    
    def __call__(self, state: MAHState) -> MAHState:
        """
        LangGraph node execution.
        
        Args:
            state: Current MAH state
        
        Returns:
            Updated state with ODE trajectory
        """
        print(f"⚙️ [Simulator] Running Neural ODE simulation...")
        
        # Get initial state
        z0 = state.get('ode_state')
        if z0 is None:
            # Initialize if not present
            z0 = torch.randn(len(state['node_names']), 4)
            state['ode_state'] = z0
        
        # Time span
        t_span = torch.linspace(0, 10, self.simulation_steps)
        
        # Solve ODE (dense mode for now - PyG mode requires Data object)
        try:
            self.ode_model.to_dense_mode()
            
            def ode_func(t, z):
                return self.ode_model(t, z, data=None)
            
            trajectory = odeint(ode_func, z0, t_span, method='euler')
            
            # Update state
            state['ode_trajectory'] = trajectory
            state['simulation_time'] = t_span[-1].item()
            state['last_agent'] = 'simulator'
            state['workflow_stage'] = 'simulate'
            
            print(f"⚙️ [Simulator] Completed simulation: {trajectory.shape}")
            
        except Exception as e:
            print(f"⚙️ [Simulator] Simulation failed: {e}")
            state['ode_trajectory'] = None
        
        return state
