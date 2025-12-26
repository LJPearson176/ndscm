import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CausalAttention(nn.Module):
    """
    The Operational Realization of the Time-Varying Graph G(t).
    Uses Multi-Head Attention to determine 'Soft Adjacency'.
    """
    def __init__(self, latent_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert latent_dim % num_heads == 0, "Latent dim must be divisible by num_heads"
        
        self.d_k = latent_dim // num_heads
        self.num_heads = num_heads
        self.latent_dim = latent_dim

        # Linear projections for Query (Effect), Key (Potential Cause), Value (State Content)
        self.W_q = nn.Linear(latent_dim, latent_dim)
        self.W_k = nn.Linear(latent_dim, latent_dim)
        self.W_v = nn.Linear(latent_dim, latent_dim)
        
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor, forced_attn: torch.Tensor = None):
        """
        z: [Batch, Sequence_Length, Latent_Dim] or [Batch, Latent_Dim]
        If z is [Batch, Latent_Dim], we treat it as 1-step sequence or use unsqueeze.
        forced_attn: Optional [Batch, Heads, Seq, Seq] tensor to OVERRIDE G(t).
        
        Returns:
            context: The aggregated influence from parents [Batch, ..., Latent_Dim]
            attn_weights: The adjacency matrix G(t) [Batch, Heads, Seq_Len, Seq_Len]
        """
        if z.dim() == 2:
            z = z.unsqueeze(1) # Add sequence dim if missing (single time step node set)

        batch_size, seq_len, _ = z.size()

        # Projections
        query = self.W_q(z).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        key   = self.W_k(z).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        value = self.W_v(z).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Causal Adjacency Generation: dot(Q, K^T)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Soft Adjacency
        attn_weights = F.softmax(scores, dim=-1)
        
        # Override if forced_attn provided
        if forced_attn is not None:
            # Assume shape match or broadcast
            attn_weights = forced_attn
        
        # Pruning / Dropout
        attn_weights = self.dropout(attn_weights)

        # Context (Effect of Causes)
        context = torch.matmul(attn_weights, value)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.latent_dim)
        
        return self.out_proj(context), attn_weights
