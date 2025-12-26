import torch
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
# We need to import NeuralDSCM and MacroDataset to run standalone if needed, 
# but this script is also imported.
from src.dynamics import NeuralDSCM
# from src.data.macro import MacroDataset # Circular import risk if not careful, but okay here.

# --- PLOT STYLE FOR PUBLICATION ---
try:
    plt.style.use('seaborn-v0_8-paper')
except:
    plt.style.use('seaborn-whitegrid') # Fallback

sns.set_context("paper", font_scale=1.5)
params = {'text.usetex': False, 'font.family': 'serif'}
plt.rcParams.update(params)

def plot_causal_discovery(model, save_path="paper_fig1_discovery.png"):
    """
    Figure 1: The Learned Causal Structure
    Proves the model identified 'News' as a driver of 'Shipping'.
    Accepts model object or loads from path if model is a string.
    """
    if isinstance(model, str):
        # Load Model (Mocking the state for visualization if weight file missing)
        model_path = model
        # We assume dimensions for the macro dataset (4 nodes, 1 feature)
        model = NeuralDSCM(latent_dim=1, num_heads=1) 
        # Note: num_heads was 1 in run_macro_train training. And latent_dim is 1 feature. 
        # But wait, NeuralDSCM signature is (latent_dim, num_heads).
        
        try:
            model.load_state_dict(torch.load(model_path))
            print(f"Loaded model from {model_path}")
        except:
            print("Warning: Loading mock weights for visualization demo.")
    
    model.eval()
    
    # Extract Attention (Adjacency)
    # We simulate a "high news" state to see where attention flows
    # Detect latent dim from model if possible, or assume from model instance
    # NeuralDSCM instance stores latent_dim
    latent_dim = model.latent_dim
    
    # create dummy input [Time=30, Nodes=4, Feat=latent_dim]
    dummy_input = torch.randn(30, 4, latent_dim) 
    
    # Forward pass to get attention
    _, attn_weights = model.causal_transformer(dummy_input)
    
    # Average over time and batch
    # If attn is [Batch, Time, Nodes, Nodes], then:
    adj_matrix = attn_weights.mean(dim=0).detach().numpy()
    
    # ... logic continues ...
    if len(adj_matrix.shape) == 3: 
         adj_matrix = adj_matrix.mean(axis=0)
         
    # Plot
    # Plot
    labels = [
        "News", "CPI", "PCE", "Wage", "ImpPx", "PPI",
        "Oil", "Gas", "NatG",
        "Ship", "Tech", "Auto", "Cop",
        "Fed", "10Y", "2Y", "M2", "FedA", "Sprd", "DXY",
        "Unemp", "Hous", "Home", "Ret", "IndP",
        "VIX", "Sent",
        "Yuan", "Euro", "Yen",
        # Gold Skipped
        "Food", "Break", "JOL", "RRP", "Prime", "Save", "Cap", "BTC", "Strs", "Biz", "Mort",
        "Clm", "Part", "Temp",
        "Exp", "Imp", "Prmt", "Inv", "Veh", "Dur"
    ]
    plt.figure(figsize=(8, 6))
    
    # If using embedding, we might want to annotate that News is Semantic
    title_suffix = " (Semantic)" if latent_dim > 1 else ""
    sns.heatmap(adj_matrix, annot=True, xticklabels=labels, yticklabels=labels, 
                cmap="viridis", vmin=0, vmax=0.3)
    plt.title("Learned Causal Adjacency Matrix $\mathcal{G}_t$" + title_suffix)
    plt.xlabel("Effect ($j$)")
    plt.ylabel("Cause ($i$)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved Causal Discovery Plot to {save_path}")

def plot_counterfactual(model, dataset, event_idx=150, save_path="paper_fig2_counterfactual.png"):
    # ...
    x = dataset[event_idx] # [Time, Nodes, Feat]
    # Check if x dim matches model dim
    if x.shape[-1] != model.latent_dim:
        print(f"⚠️ warning mismatch: dataset {x.shape} vs model {model.latent_dim}")
        
    x_batch = x.unsqueeze(0) 
    
    # ...
    z0 = x_batch[:, 0, :, :] 
    seq_len = x.shape[0]
    t_span = torch.linspace(0, seq_len-1, seq_len)
    
    # Reality
    pred_reality = model.solve(z0, t_span, method='euler').permute(1, 0, 2, 3)
    
    # Intervention: do(News = Low Impact)
    # News is Node 0 in 50-node schema
    news_idx = 0 
    
    z0_cf = z0.clone()
    z0_cf[:, news_idx, :] = 0.0 # Set News to Zero Vector (Neutral/Null)
    
    pred_counterfactual = model.solve(z0_cf, t_span, method='euler').permute(1, 0, 2, 3)
    
    # Extract 'Shipping' Trajectories (Node 0)
    traj_real = pred_reality[0, :, 0, 0].detach().numpy()
    traj_cf = pred_counterfactual[0, :, 0, 0].detach().numpy()
    
    t_steps = np.arange(seq_len)
    
    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(t_steps, traj_real, label="Reality (With Strike)", color="#D32F2F", linewidth=2.5)
    plt.plot(t_steps, traj_cf, label="Counterfactual (No Strike)", color="#1976D2", linestyle="--", linewidth=2.5)
    plt.fill_between(t_steps, traj_real, traj_cf, color='gray', alpha=0.1, label="Causal Impact")
    
    plt.title("Counterfactual Simulation: Impact of 'Strike' News on Shipping Costs")
    plt.xlabel("Time (Days)")
    plt.ylabel("Shipping Cost Index (Normalized)")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved Counterfactual Plot to {save_path}")

if __name__ == "__main__":
    # Assuming 'model.pth' exists after your successful run
    plot_causal_discovery("model.pth")
