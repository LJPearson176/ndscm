import torch
import torch.nn as nn

try:
    from torchdiffeq import odeint
except ImportError:
    odeint = None

class MultiHeadCausalAttention(nn.Module):
    def __init__(self, latent_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = latent_dim // num_heads
        self.latent_dim = latent_dim
        
        # Projections for Q, K, V
        self.W_q = nn.Linear(latent_dim, latent_dim)
        self.W_k = nn.Linear(latent_dim, latent_dim)
        self.W_v = nn.Linear(latent_dim, latent_dim)
        
        # Output projection
        self.W_o = nn.Linear(latent_dim, latent_dim)
        
        # Learnable Temperature
        self.scale = torch.sqrt(torch.FloatTensor([self.d_head]))

    def forward(self, z, forced_attn=None, temperature=1.0, hard_attention=False):
        # z shape: (Batch, Time, Nodes, Latent)
        # Note: If Time dim is missing in ODE (Batch, Nodes, Latent), we unsqueeze
        if z.dim() == 3:
            z = z.unsqueeze(1) # (B, 1, N, D)
            
        batch, time, nodes, dim = z.shape
        
        # 1. Project & Split Heads
        q = self.W_q(z).view(batch, time, nodes, self.num_heads, self.d_head).transpose(2, 3) 
        k = self.W_k(z).view(batch, time, nodes, self.num_heads, self.d_head).transpose(2, 3)
        v = self.W_v(z).view(batch, time, nodes, self.num_heads, self.d_head).transpose(2, 3)
        
        # 2. Causal Discovery (Self-Attention over Nodes)
        scores = torch.einsum('bthnd,bthmd->bthnm', q, k) / self.scale.to(z.device)
        
        # --- SURGICAL BIAS (Neuro-Surgery) ---
        if hasattr(self, 'attn_bias'):
             # Bias shape: [Nodes, Nodes]
             # Broadcast to [1, 1, 1, Nodes, Nodes]
             bias_broad = self.attn_bias.view(1, 1, 1, nodes, nodes).to(z.device)
             scores = scores + bias_broad

        # --- REFLECTIVE ADAPTATION ---
        if hasattr(temperature, 'shape') and len(temperature.shape) > 0:
            if temperature.shape[0] == nodes:
                 temp_broad = temperature.view(1, 1, 1, nodes, 1).to(z.device)
                 scores = scores / temp_broad
                 final_tau = 1.0 
            else:
                 scores = scores / temperature
                 final_tau = 1.0
        else:
             scores = scores / temperature
             final_tau = 1.0

        # 3. Structural Adjacency
        if forced_attn is not None:
            adj_tensor = forced_attn
        else:
            if hard_attention:
                adj_tensor = torch.nn.functional.gumbel_softmax(scores, tau=final_tau, hard=True, dim=-1)
            else:
                adj_tensor = torch.softmax(scores, dim=-1) 
            
        # 4. Aggregation (Value)
        context_heads = torch.einsum('bthnm,bthmd->bthnd', adj_tensor, v)
        
        # 5. Concat and Output
        context_reshaped = context_heads.transpose(2, 3).contiguous().view(batch, time, nodes, self.latent_dim)
        output = self.W_o(context_reshaped)
        
        # If input was 3D, return 3D
        if output.size(1) == 1:
            output = output.squeeze(1)
            adj_tensor = adj_tensor.squeeze(1)
            
        return output, adj_tensor


class NeuralDSCM(nn.Module):
    """
    The Dynamics Engine: Wraps the Transformer in a Neural ODE.
    Equation: dZ_t = f(Z_t, G_t)dt
    """
    def __init__(self, latent_dim: int, num_heads: int):
        super().__init__()
        self.latent_dim = latent_dim
        self.causal_transformer = MultiHeadCausalAttention(latent_dim, num_heads)
        
        # State logic for ODE Solver
        self.temperature = 1.0
        self.hard_attention = False
        
        # Mapping from Context (Effect of Causes) to Derivative dZ/dt
        self.drift_net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, latent_dim)
        )
        
        # Diffusion term (optional, for SDE extension)
        self.diffusion_net = nn.Linear(latent_dim, latent_dim)
        
        # SDE Attributes
        self.noise_type = "diagonal"
        self.sde_type = "ito"

    def force_edge(self, target_node_idx, parent_node_idx, strength=5.0):
        """
        Surgically implants a strong prior for a specific edge.
        This modifies the Attention Logits directly via a bias term.
        parent -> target
        """
        device = next(self.parameters()).device
        
        if not hasattr(self.causal_transformer, 'attn_bias'):
             # Initialize bias matrix if not present
             # We assume standard 10 or 50 nodes based on what we have.
             # Actually we don't know N here easily, but we can check drift_net input? No.
             # We can't know N until forward pass usually, BUT we can infer or make it dynamic.
             # Or we assume the surgeon knows the index and we just init a large enough tensor?
             # Better: Init empty, but we need size.
             # HACK: Assume max 50 nodes for now or let it fail if not sized.
             # Actually, let's assume 50 since that's the "Macro History 50".
             self.causal_transformer.attn_bias = torch.zeros(50, 50).to(device)
             
        print(f"💉 SURGEON: Injecting hard edge {parent_node_idx} -> {target_node_idx} (Strength: {strength})")
        # Attn Bias shape: [Target, Source] -> [Nodes, Nodes]
        # In scores: 'bthnm' (Batch, Time, Heads, Target(n), Source(m))
        # So we want bias[n, m] += strength
        self.causal_transformer.attn_bias[target_node_idx, parent_node_idx] += strength

    def forward(self, t, z, forced_attn=None):
        """
        Calculates the instantaneous change dZ/dt.
        """
        # 1. Generate Evolving Causal Structure G(t) & process context
        if forced_attn is None and hasattr(self, 'forced_attn_signal'):
             forced_attn = self.forced_attn_signal

        # context represents the aggregated influence of parents
        # Pass current temperature state
        context, attn_weights = self.causal_transformer(z, forced_attn=forced_attn, temperature=self.temperature, hard_attention=self.hard_attention)
        
        # 2. Compute drift (dZ/dt) based on the context
        dz_dt = self.drift_net(context)
        
        return dz_dt

    def solve(self, z0: torch.Tensor, t_span: torch.Tensor, method='dopri5', temperature=1.0, hard=False):
        """
        Integrates the system over t_span.
        Supports 'temperature' for sharpening attention.
        Supports 'hard' for Gumbel-Softmax discrete choices.
        """
        # Set dynamic state
        self.temperature = temperature
        self.hard_attention = hard
        
        if odeint is None:
            raise ImportError("torchdiffeq is required for solve()")
        
        # ODE Solver
        traj = odeint(self, z0, t_span, method=method)
        
        # Reset 
        self.temperature = 1.0
        self.hard_attention = False
        return traj

    # Note: Removed SDE specific f/g wrappers for brevity as main usage is NeuralODE. 
    # If SDE is needed, restore them.
    # Restoring SDE wrappers for compatibility:
    def f(self, t, z):
        flattened_size = z.size()
        batch_size = flattened_size[0]
        seq_len = flattened_size[1] // self.latent_dim
        z_reshaped = z.view(batch_size, seq_len, self.latent_dim)
        dz_dt = self.forward(t, z_reshaped)
        return dz_dt.view(batch_size, -1)

    def g(self, t, z):
        batch_size = z.size(0)
        seq_len = z.size(1) // self.latent_dim
        z_reshaped = z.view(batch_size, seq_len, self.latent_dim)
        sigma = self.diffusion_net(z_reshaped)
        return sigma.view(batch_size, -1)
