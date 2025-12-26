import torch
from torch.utils.data import DataLoader
from src.data import SyntheticODELab, TimeSeriesDataset
from src.dynamics import NeuralDSCM
from src.train import CausalTrainer
import os

def run_training_sim():
    print("Initializing Training Simulation...")
    
    # 1. Generate Data
    BATCH_SIZE = 4
    SEQ_LEN = 5
    LATENT_DIM = 16
    SAMPLES = 20
    
    print("Generating Synthetic Data...")
    trajectories, t_span, adj = SyntheticODELab.get_linear_coupled_ode(
        num_samples=SAMPLES, seq_len=SEQ_LEN, latent_dim=LATENT_DIM
    )
    print(f"Data Shape: {trajectories.shape}") # [Batch, Time, Seq, Dim]
    
    dataset = TimeSeriesDataset(trajectories, t_span)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 2. Init Model
    model = NeuralDSCM(latent_dim=LATENT_DIM, num_heads=4)
    
    # Anneal sparsity from 0.1 to 0.01 over 10 steps
    from src.train import LossWeightScheduler
    scheduler = LossWeightScheduler(start_val=0.1, end_val=0.01, decay_steps=10)
    
    trainer = CausalTrainer(model, learning_rate=0.01, sparsity_scheduler=scheduler)
    
    # 3. Training Loop (Small dummy run)
    print("Starting Training Loop...")
    epochs = 3 
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        for i, (t_batch, z_batch) in enumerate(dataloader):
            # t_batch is repeated for batch usually, but here dataset returns single tensor per item?
            # Our custom dataset returns t_span for each item.
            # Since t_span is shared, we use the first one from batch
            t_query = t_batch[0] 
            
            loss = trainer.train_step(t_query, z_batch, augment=(i % 2 == 0))
            epoch_loss += loss
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(dataloader):.4f}")
        
    print("Training Simulation Completed.")

if __name__ == "__main__":
    run_training_sim()
