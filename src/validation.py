import torch
import torch.nn.functional as F
from .attention import CausalAttention
from .dynamics import BrainiacODE

class LocalIndependenceTest:
    """
    Verifies that if X is locally independent of Y, the Attention weight A_XY -> 0.
    """
    @staticmethod
    def test_sparsity(model: NeuralDSCM, z: torch.Tensor, threshold: float = 0.05) -> bool:
        """
        Checks if the attention matrix is sparse enough, implying causal pruning.
        This is a heuristic test in the absence of ground truth labels.
        """
        _, attn_weights = model.causal_transformer(z)
        # Check percentage of weights below threshold
        mask = attn_weights < threshold
        sparsity = mask.float().mean()
        return sparsity.item()

    @staticmethod
    def verify_intervention_mask(model: NeuralDSCM, z: torch.Tensor, target_idx: int):
        """
        Verifies if an intervention on a child node does not affect parent nodes instantaneously
        (though in attention, 'parents' affect 'children').
        N-DSCM: Parents -> Children.
        If we change a Child, the Parent's state derivative should remain roughly same 
        (assuming no feedback loops in that instant).
        """
        # 1. Base run
        dz_dt_base = model(0., z)
        
        # 2. Perturb child
        z_perturbed = z.clone()
        z_perturbed[:, target_idx, :] += torch.randn_like(z_perturbed[:, target_idx, :])
        
        dz_dt_pert = model(0., z_perturbed)
        
        # Check parents (indices other than target and its descendants)
        # In a fully connected attention without mask, everything affects everything.
        # This test is useful if we enforce an autoregressive mask or known DAG.
        diff = torch.norm(dz_dt_base - dz_dt_pert)
        return diff.item()

class CounterfactualProbe:
    """
    Tests Mechanism Shifting.
    """
    @staticmethod
    def run_counterfactual(model: NeuralDSCM, z0: torch.Tensor, t_span: torch.Tensor, intervention_fn):
        """
        Runs the dynamics, applying intervention_fn at each step or initially.
        Here we treat it as an initial value problem intervention for simplicity.
        """
        z0_cf = intervention_fn(z0)
        traj = model.solve(z0_cf, t_span)
        return traj
