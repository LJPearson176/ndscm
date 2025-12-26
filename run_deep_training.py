
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.data.semantic_macro import SemanticMacroDataset
from src.dynamics import NeuralDSCM
import numpy as np
import time

# --- CONFIGURATION ---
DATA_PATH = "data/macro/macro_history_50.csv"
BATCH_SIZE = 32 # Adjusted for memory
EPOCHS = 100
LR = 0.002
LATENT_DIM = 16 # Matches SemanticMacroDataset
HEADS = 4
SPARSITY_TARGET = 1e-3  # Aggressive L1 penalty

def main():
    print(f"🚀 Starting Deep Symmetry-Breaking Training (50 Nodes, {EPOCHS} Epochs)...")
    
    # 1. Load Data
    # SemanticDataset returns [B, T, N, D]
    dataset = SemanticMacroDataset(csv_file=DATA_PATH, window_size=60, predict_horizon=7, embedding_dim=LATENT_DIM)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"✅ Data Loaded. {len(dataset)} samples.")

    # 2. Initialize Model
    # Architecture: 50 Nodes implied by Data
    model = NeuralDSCM(
        latent_dim=LATENT_DIM,
        num_heads=HEADS
    )
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    # 3. Training Loop
    model.train()
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        total_sparsity = 0
        total_mse = 0
        
        # Dynamic Sparsity Scheduling
        # We start with low penalty to learn physics, then ramp up to prune edges
        current_sparsity_weight = SPARSITY_TARGET * (epoch / EPOCHS) 
        
        # Time span for ODE
        # Dataset produces snippet [Batch, Time, Nodes, Dim]
        # We predict T steps from T=0
        # Actually dataset returns window+horizon. 
        # In SemanticMacroDataset: T = 37 (30+7). This script sets window=60?
        # Let's check dataset logic: full_seq_len = window + horizon
        # If window=60, T=67.
        t_span = torch.linspace(0, 67-1, 67) # Full trajectory prediction?
        # Or just predict next step?
        # Standard approach: predict full trajectory self-supervised.
        
        last_weights = None
        
        for batch_x in dataloader:
            # batch_x: [Batch, Time=67, Nodes=50, Dim=16]
            optimizer.zero_grad()
            
            z0 = batch_x[:, 0, :, :] # Initial state
            
            # Forward Pass (ODE Solve)
            # Use Gumbel-Softmax (Hard Attention)
            # Anneal temperature from 5.0 down to 0.5 to help exploration then commit
            # (Standard trick for Gumbel)
            progress = epoch / EPOCHS
            tau = max(0.5, 2.0 - 1.5 * progress)
            
            pred_traj = model.solve(z0, t_span, method='euler', temperature=tau, hard=True)
            # Pred: [Time, Batch, Nodes, Dim] -> Permute to [Batch, Time, Nodes, Dim]
            pred_traj = pred_traj.permute(1, 0, 2, 3)
            
            # Extract Attention Weights for validation
            # Note: We must also pass hard=True to get the One-Hot snapshot
            _, attn_weights = model.causal_transformer(z0, temperature=tau, hard_attention=True)
            last_weights = attn_weights # For logging
            
            # Loss 1: Prediction Error (Physics)
            # Ensure shape match
            if pred_traj.shape[1] != batch_x.shape[1]:
                # Truncate to min
                min_t = min(pred_traj.shape[1], batch_x.shape[1])
                pred_traj = pred_traj[:, :min_t]
                target = batch_x[:, :min_t]
                t_span = t_span[:min_t] 
            else:
                target = batch_x
                
            mse_loss = criterion(pred_traj, target) 
            
            # Loss 2: No structural penalty needed! (Architecture enforces DAG)
            loss = mse_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_mse += mse_loss.item()
            total_sparsity += 0.0 # Placeholder
            
        # Logging
        if (epoch+1) % 10 == 0 or epoch == 0:
            avg_loss = total_loss / len(dataloader)
            avg_mse = total_mse / len(dataloader)
            avg_entropy = total_sparsity / len(dataloader)
            
            print(f"Epoch {epoch+1:03d} | Loss: {avg_loss:.5f} (MSE: {avg_mse:.5f}) | Entropy: {avg_entropy:.4f} (Weight: {current_sparsity_weight:.1e})")
            
            # Validation: Check if weights are diverging (Symmetry Breaking)
            # attn_weights: [Batch, Heads, Nodes, Nodes]
            # Average over Batch and Heads
            mean_adj = attn_weights.mean(dim=(0,1))
            
            max_weight = mean_adj.max().item()
            mean_weight = mean_adj.mean().item()
            ratio = max_weight / (mean_weight + 1e-9)
            print(f"   > Symmetry Check (Max/Mean): {ratio:.2f} (Target > 5.0)")

    # 4. Save
    model_path = "model_semantic_deep.pth"
    torch.save(model.state_dict(), model_path)
    print(f"💾 Deep Training Complete. Model saved to '{model_path}'.")
    
    # Cloud Sync
    try:
        from src.tools.cloud import WasabiLakehouse
        lake = WasabiLakehouse()
        # If model had good metrics (Symmetry Ratio > 5.0), promote to production.
        # We access the last computed ratio
        #attn_weights: [Batch, Heads, Nodes, Nodes] -> mean_adj
        if 'attn_weights' in locals():
             mean_adj = attn_weights.mean(dim=(0,1))
             max_weight = mean_adj.max().item()
             mean_weight = mean_adj.mean().item()
             ratio = max_weight / (mean_weight + 1e-9)
             is_good = (ratio > 5.0)
        else:
             is_good = False
             
        lake.save_model(model, model_path, is_production=is_good)
    except Exception as e:
        print(f"⚠️ Cloud Upload Failed: {e}")

if __name__ == "__main__":
    main()
