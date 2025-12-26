
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.data.semantic_macro import SemanticMacroDataset
from src.dynamics import NeuralDSCM  # Ensure this wraps the NEW GumbelCausalAttention
from src.reflection import RecursiveReflector
from src.tools.cloud import WasabiLakehouse
from src.agents.residual_hunter import ResidualHunter
import os

# CONFIG
DATA_PATH = "data/macro/macro_history_50.csv"
BATCH_SIZE = 32
EPOCHS = 100
LR = 0.002
LATENT_DIM = 16
HEADS = 4

def main():
    print("🧠 Starting Recursive Reflective Training...")
    
    # 1. Setup
    dataset = SemanticMacroDataset(csv_file=DATA_PATH, window_size=60, predict_horizon=7, embedding_dim=LATENT_DIM)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    # Initialize Model & Reflector
    model = NeuralDSCM(latent_dim=LATENT_DIM, num_heads=HEADS) 
    reflector = RecursiveReflector(num_nodes=50, surprise_thresh=0.05)
    
    # Initialize Journal & Hunter
    from src.journal import EpistemicJournal
    journal = EpistemicJournal()
    hunter = ResidualHunter(data_path=DATA_PATH, journal=journal)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    # Time span for ODE
    # Dataset produces snippet [Batch, Time=67, Nodes=50, Dim=16]
    # We predict full trajectory
    t_span = torch.linspace(0, 67-1, 67)
    
    model.train()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        
        # Get current plasticity state (Nodes that need help)
        current_temps = reflector.temperatures
        
        for batch_x in dataloader:
            # batch_x: [B, T, N, D]
            optimizer.zero_grad()
            
            z0 = batch_x[:, 0, :, :]
            
            # Forward Pass with DYNAMIC PLASTICITY
            # Hot nodes will explore random edges; Cold nodes will stick to what works
            # We use hard=True for Gumbel
            pred_traj = model.solve(z0, t_span, method='euler', temperature=current_temps, hard=True)
            pred_traj = pred_traj.permute(1, 0, 2, 3)
            
            # Align shapes if needed
            if pred_traj.shape[1] != batch_x.shape[1]:
                min_t = min(pred_traj.shape[1], batch_x.shape[1])
                pred_traj = pred_traj[:, :min_t]
                target = batch_x[:, :min_t]
            else:
                target = batch_x
            
            loss = criterion(pred_traj, target)
            loss.backward()
            optimizer.step()
            
            # REFLECT: Update plasticity based on error
            # If the model missed 'Fin_Stress', heat it up for next batch!
            reflector.observe(pred_traj, target)
            
            total_loss += loss.item()
            
        # Logging
    # Logging & Intervention
        if (epoch+1) % 5 == 0:
            avg_loss = total_loss / len(dataloader)
            
            # Identify which nodes are "Melting" (High Temp)
            hot_indices = torch.where(reflector.temperatures > 2.0)[0]
            frozen_indices = torch.where(reflector.temperatures < 0.1)[0]
            
            print(f"Epoch {epoch+1:03d} | Loss: {avg_loss:.4f}")
            print(f"   > 🧊 Crystallized Nodes: {len(frozen_indices)} (Structure Locked)")
            print(f"   > 🔥 Melting Nodes:      {len(hot_indices)} (Active Re-wiring)")
            if len(hot_indices) > 0:
                print(f"     Focusing on: {hot_indices.tolist()[:10]}...")
                
            # --- RESIDUAL HUNTER LOOP ---
            # Monitor Phase 38: Gradient-Free Discovery
            if len(hot_indices) > 0:
                node_names = dataset.node_names # Ensure node names alignment
                for idx in hot_indices:
                    target_name = node_names[idx]
                    
                    # Compute Residuals for this batch (Use last batch from loop)
                    # pred_traj: [B, T, N, D], target: [B, T, N, D]
                    # We average over Batch & Time to get general alignment error vector?
                    # No, hunter wants (Time) vector.
                    
                    # Extract residual for the target node
                    # Shape: [B, T, N, D] -> [B, T, D] for specific node
                    # But actually we compare raw values?
                    # The dataset has embedding dim. D=16.
                    # We can't correlate 16-dim vector with 1D history easily.
                    # Wait, macro_history_50.csv is the raw data (1D per node).
                    # But the model outputs Latent D=16.
                    # We are computing loss on Latent Space?
                    # YES. `SemanticMacroDataset` embeds the raw csv into Latent Dim.
                    # So `pred_traj` is latent. `target` is latent.
                    # The residual is in Latent Space.
                    # `ResidualHunter` wants to correlate with Raw CSV columns.
                    # We need to Project Residual back to 1D? Or just take Norm?
                    # Heuristic: The magnitude of error (Norm) represents "Unexplained Variance".
                    # If Norm(Error) correlates with Bitcoin, then Bitcoin explains the Variance.
                    
                    res_latent = (pred_traj - target)[..., idx, :] # [B, T, D]
                    res_norm = res_latent.norm(dim=-1) # [B, T] - Magnitude of error
                    
                    # Ask the Hunter
                    missing_parent = hunter.hunt_cause(target_name, res_norm, node_names)
                    
                    if missing_parent:
                        if missing_parent in node_names:
                            parent_idx = node_names.index(missing_parent)
                            
                            # PERFORM SURGERY
                            model.force_edge(target_node_idx=idx, parent_node_idx=parent_idx, strength=5.0)
                            
                            # Cool down the node (Reflector acknowledges the help)
                            reflector.temperatures[idx] = 1.0 # Reset to neutral
                        else:
                            print(f"⚠️ Hunter found '{missing_parent}' but not in ontology.")

    # Save
    model_path = "model_reflective.pth"
    torch.save(model.state_dict(), model_path)
    print("✅ Reflective Training Complete.")
    
    # Cloud Sync
    if os.getenv("WASABI_ACCESS_KEY"):
        try:
            lake = WasabiLakehouse()
            # Promote if crystallized nodes > 40 (mostly solved)
            is_good = (len(frozen_indices) > 40)
            lake.save_model(model, model_path, is_production=is_good)
        except Exception as e:
            print(f"Cloud Upload Error: {e}")

if __name__ == "__main__":
    main()
