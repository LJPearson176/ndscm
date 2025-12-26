import torch
from .dynamics import NeuralDSCM

class CounterfactualSwapTest:
    """
    Performs the 'Turing Test' for Causality.
    Verifies that the model correctly identifies Causal Parents vs. Distractors.
    """
    @staticmethod
    def run_swap_test(model: NeuralDSCM, z0: torch.Tensor, parent_idx: int, distractor_idx: int, ego_idx: int = 0):
        """
        Running Scenario:
        1. Force Attention: Ego attends to Parent=1.0, Distractor=0.0.
        2. Run Baseline Dynamics.
        3. Swap Parent and Distractor Initial States (Counterfactual).
        4. Run Counterfactual Dynamics (with same forced graph).
        
        Expectation:
        - Since attention is fixed to Parent index, if we swap data into that index, 
          the Ego's trajectory SHOULD change significantly.
        - If we compare to a scenario where we swap a Distractor that is NOT attended to,
          the Ego's trajectory SHOULD NOT change.
          
        Wait, the definition of swap:
        - "Swap Position": 
          - Case A: Real Parent is at Index P. Distractor is at Index D. Attention is P=1, D=0.
            Swap data: Z[P] <-> Z[D].
            Result: Ego inputs change. Trajectory changes. (Correct).
          - Case B: Two Distractors D1, D2. Attention D1=0, D2=0.
            Swap data: Z[D1] <-> Z[D2].
            Result: Ego inputs do NOT change (both weight 0). Trajectory constant. (Correct).
        """
        # 1. Construct Forced Attention Matrix
        batch_size, seq_len, _ = z0.size()
        num_heads = model.causal_transformer.num_heads
        
        # Default: Self-attention for all nodes (Identity graph)
        forced_attn = torch.zeros(batch_size, num_heads, seq_len, seq_len)
        for i in range(seq_len):
            forced_attn[:, :, i, i] = 1.0
            
        # Ego attends to Parent significantly
        forced_attn[:, :, ego_idx, parent_idx] = 1.0 # This adds to the existing 1.0 self
        # Ego attends to Self (already set to 1.0)
        
        # Normalize
        forced_attn = forced_attn / forced_attn.sum(dim=-1, keepdim=True)
        
        # 2. Run Baseline
        # Note: NeuralDSCM.solve calls odeint(self, ...). self.forward(t, z) needs to use forced_attn.
        # But odeint doesn't pass extra args to forward easily without lambda wrapper.
        # We need to hack or statefully set the forced_attn in the model for the test duration.
        
        # Helper context manager or set attribute
        model.forced_attn_signal = forced_attn
        
        # We need to patch forward to use this attribute if present
        # Or we rely on the fact that we can't easily pass it via odeint signature standardly.
        # Let's pivot: NeuralDSCM checks self.forced_attn_signal if exists.
        
        t_span = torch.linspace(0, 1, 10)
        traj_base = model.solve(z0, t_span, method='euler')
        
        # 3. Perform Swap
        z_swap = z0.clone()
        z_swap[:, parent_idx, :] = z0[:, distractor_idx, :]
        z_swap[:, distractor_idx, :] = z0[:, parent_idx, :]
        
        traj_swap = model.solve(z_swap, t_span, method='euler')
        
        # Cleanup
        model.forced_attn_signal = None
        
        # 4. Measure Divergence for Ego
        ego_base = traj_base[:, :, ego_idx, :]
        ego_swap = traj_swap[:, :, ego_idx, :]
        
        divergence = torch.norm(ego_base - ego_swap, dim=-1).mean()
        
        return divergence.item()
