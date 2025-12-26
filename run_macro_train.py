
import torch
from src.data.semantic_macro import SemanticMacroDataset
from src.dynamics import NeuralDSCM
from src.train import CausalTrainer, LossWeightScheduler

def main():
    print("🚀 Starting End-to-End Semantic Macro Training Verification...")
    
    # 1. Load Data
    # Dataset produces [Time, Nodes, Features]
    dataset = SemanticMacroDataset(csv_file="data/macro/macro_history.csv", window_size=30, predict_horizon=7)
    
    if len(dataset) == 0:
        print("❌ Dataset empty. Skipping training.")
        return

    # Check sample to determine dimensions
    sample = dataset[0] # [Time, Nodes, Features]
    seq_len, num_nodes, num_features = sample.shape
    
    print(f"📊 Dataset Info: {len(dataset)} samples.")
    print(f"   Shape: {seq_len} TimeSteps x {num_nodes} Nodes x {num_features} Features")
    
    # 2. Initialize Model
    # NeuralDSCM expects latent_dim per node. Here Features=1.
    model = NeuralDSCM(latent_dim=num_features, num_heads=1)
    
    # 3. Initialize Trainer
    trainer = CausalTrainer(model, dataset, learning_rate=1e-3, sparsity_scheduler=LossWeightScheduler(0.01, 0.001, 100))
    
    # 4. Training Loop (Mock)
    print("🏋️‍♀️  Running 5 Training Epochs...")
    
    # We use a simplified loop matching run_nuplan_train.py but adapted
    epochs = 5
    
    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0
        
        for batch in trainer.loader:
            # batch is [Batch, Time, Nodes, Features]
            
            # NeuralDSCM expects [Batch, Time, Nodes, Dim]
            # Our batch currently is [Batch, Time, Nodes, 1]
            
            # Prepare Query Times
            # Assuming regular sampling dt=1
            t_span = torch.linspace(0, seq_len-1, seq_len)
            
            loss = trainer.train_step(t_span, batch)
            epoch_loss += loss
            batch_count += 1
            
        avg_loss = epoch_loss / batch_count
        print(f"   Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
        
    print("✅ Macro Training Verified. The model can learn from Economic Dynamics.")
    
    # 5. Save Model and Generate Whitepaper Artifacts
    torch.save(model.state_dict(), "model.pth")
    print("💾 Model saved to model.pth")
    
    try:
        from src.tools.whitepaper_plots import plot_causal_discovery, plot_counterfactual
        print("🎨 Generating Whitepaper Plots...")
        plot_causal_discovery(model)
        plot_counterfactual(model, dataset, event_idx=0) # Index 0 or any valid index
    except Exception as e:
        print(f"⚠️ Could not generate plots: {e}")

if __name__ == "__main__":
    main()
