import torch
from .dynamics import NeuralDSCM
from .policy import PolicyIntegrator

class PolicyFidelityProbe:
    """
    Verifies that the world model branches correctly under intervention.
    Test: E[Z_obs] vs E[Z_int]
    """
    @staticmethod
    def measure_branching_divergence(
        model: NeuralDSCM, 
        policy_integrator: PolicyIntegrator,
        z0: torch.Tensor, 
        time_horizon: torch.Tensor,
        action: torch.Tensor
    ):
        """
        Compares the trajectory of the system with and without the action intervention.
        """
        # 1. Observational Run (Passive)
        # We assume z0 is just state. If we need "Null Action", we might interpret that.
        # Here, Observational = Evolution of Z without policy token injection 
        # (or with a 'zero' token if architecture demands).
        
        # Let's assume Observational = No Policy Token injected (shorter sequence or distinct mode)
        # However, PolicyIntegrator extends Z. 
        # Base model forward expects [Batch, Seq, Dim].
        
        # Z_obs: Integrate z0 directly
        traj_obs = model.solve(z0, time_horizon, method='euler')
        
        # 2. Interventional Run (Active)
        # Inject Action Token
        z_int_0 = policy_integrator.inject_policy(z0, action)
        # Integrate z_int (Dimension is now Seq+1)
        traj_int = model.solve(z_int_0, time_horizon, method='euler')
        
        # 3. Compare Trajectories
        # traj_int has extra token. We compare the original state tokens.
        # traj_obs: [Time, Batch, Seq, Dim]
        # traj_int: [Time, Batch, Seq+1, Dim]
        
        # Extract original nodes from traj_int
        seq_len = z0.size(1)
        traj_int_projected = traj_int[:, :, :seq_len, :]
        
        # L2 Distance over time
        divergence = torch.norm(traj_int_projected - traj_obs, dim=-1).mean(dim=[1, 2]) # Average over batch and nodes
        
        return divergence # [Time] vector showing separation
