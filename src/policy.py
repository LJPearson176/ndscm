import torch
import torch.nn as nn

class PolicyIntegrator(nn.Module):
    """
    Couples the world model with action-priors.
    """
    def __init__(self, action_dim: int, latent_dim: int):
        super().__init__()
        self.action_encoder = nn.Linear(action_dim, latent_dim)

    def inject_policy(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Appends a 'Policy Token' to the latent state sequence.
        z: [Batch, Seq_Len, Latent_Dim]
        action: [Batch, Action_Dim]
        """
        batch_size = z.size(0)
        
        # Embed action
        a_emb = self.action_encoder(action) # [Batch, Latent_Dim]
        
        # Reshape for sequence
        a_emb = a_emb.unsqueeze(1) # [Batch, 1, Latent_Dim]
        
        # Append to sequence
        z_extended = torch.cat([z, a_emb], dim=1)
        
        return z_extended

    def counterfactual_intervention(self, z_seq: torch.Tensor, target_idx: int, value: torch.Tensor):
        """
        Performs a hard intervention do(X_idx = value).
        In the N-DSCM, this might involve clamping the state 
        or masking the gradients for that specific node.
        
        z_seq: [Batch, Seq_Len, Latent_Dim]
        """
        z_modified = z_seq.clone()
        z_modified[:, target_idx, :] = value
        return z_modified
