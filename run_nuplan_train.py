import torch
from torch.utils.data import DataLoader
from src.dynamics import NeuralDSCM
from src.train import CausalTrainer, LossWeightScheduler
from src.adapters import NuPlanAdapter, MockNuPlanDataset

def compute_shd(learned_adj, true_adj):
    """
    Structural Hamming Distance.
    Sum of absolute differences between binary graphs.
    Both inputs should be [Batch, Nodes, Nodes] or similar.
    """
    # 1. Binarize Learned (Threshold attention)
    learned_bin = (learned_adj > 0.1).float()
    
    # 2. Compute Difference
    diff = torch.abs(learned_bin - true_adj)
    
    # 3. Sum over edges (excluding diagonal if self-loops are consistent)
    # We sum everything for simplicity.
    return diff.sum() / learned_adj.size(0) # Average per batch item

def run_nuplan_train():
    print("Initiating Large-Scale 'NuPlan' Training Run...")
    
    # Config
    NUM_SAMPLES = 50
    SEQ_LEN = 20
    NUM_NODES = 5
    FEAT_DIM = 4 # x, y, vx, vy
    LATENT_DIM = 8 # Embedding size
    BATCH_SIZE = 10
    EPOCHS = 5
    
    # 1. Data
    print("Generating Mock NuPlan Data...")
    dataset = MockNuPlanDataset(num_samples=NUM_SAMPLES, seq_len=SEQ_LEN, num_nodes=NUM_NODES, feat_dim=FEAT_DIM)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 2. Model
    # Note: We need an encoder to map Feat -> Latent. 
    # For now, we linear project inside the training loop or assume model handles it.
    # NeuralDSCM expects [Batch, Seq, Latent]. Our data is [Batch, Time, Nodes, Feat].
    # Let's add a simple linear encoder here for the demo.
    model = NeuralDSCM(latent_dim=LATENT_DIM, num_heads=2)
    encoder = torch.nn.Linear(FEAT_DIM, LATENT_DIM)
    
    # Scheduler
    scheduler = LossWeightScheduler(start_val=0.1, end_val=0.01, decay_steps=EPOCHS*len(loader))
    trainer = CausalTrainer(model, learning_rate=1e-2, sparsity_scheduler=scheduler)
    
    # 3. Training Loop
    print("Starting Training...")
    for epoch in range(EPOCHS):
        total_loss = 0
        total_shd = 0
        steps = 0
        
        for batch_data in loader:
            # batch_data: [Batch, Time, Nodes, Feat]
            
            # Map to Latent: [Batch, Time, Nodes, Latent]
            # Flatten to [Batch*Time*Nodes, Feat] -> Encode -> Reshape
            b, t_len, n, f = batch_data.size()
            raw_flat = batch_data.view(-1, f)
            latent_flat = encoder(raw_flat)
            z_batch = latent_flat.view(b, t_len, n, LATENT_DIM)
            
            # Dynamics expects: [Batch, Time, Nodes, Dim] -> Z(t)
            # Wait, NeuralDSCM logic usually treats dim 2 as Sequence(Nodes). 
            # Trainer expects [Batch, Time, Seq, Dim]. We are good.
            
            t_query = torch.linspace(0, 1, t_len)
            
            # Train Step
            loss = trainer.train_step(t_query, z_batch)
            total_loss += loss
            
            # Monitoring SHD (Discovery vs Spatial Truth)
            # We check the learned graph at t=0
            z0 = z_batch[:, 0, :, :]
            # True Spatial Graph
            # Need raw features for distance calc. z0 corresponds to raw batch_data[:,0,:,:]
            raw_0 = batch_data[:, 0, :, :]
            true_adj = NuPlanAdapter.define_edges(raw_0, distance_threshold=2.0)
            
            # Learned Graph
            # Access internal transformer used in model
            _, attn_weights = model.causal_transformer(z0)
            # attn_weights: [Batch, Heads, Nodes, Nodes] -> Average heads
            learned_adj = attn_weights.mean(dim=1)
            
            shd = compute_shd(learned_adj, true_adj)
            total_shd += shd.item()
            steps += 1
            
        avg_loss = total_loss / steps
        avg_shd = total_shd / steps
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | SHD: {avg_shd:.2f}")

    print("Training Complete. Model has learned from 'NuPlan' trajectories.")

if __name__ == "__main__":
    run_nuplan_train()
