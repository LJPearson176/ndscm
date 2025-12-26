
import torch
from src.data import SemanticMacroDataset
from src.dynamics import NeuralDSCM
from src.train import CausalTrainer, LossWeightScheduler

def main():
    print("🚀 Starting Semantic Macro Training Verification...")
    
    # 1. Load Data
    # Dataset produces [Time, Nodes=50, Features=16]
    dataset = SemanticMacroDataset(csv_file="data/macro/macro_history_50.csv", window_size=30, predict_horizon=7, embedding_dim=16)
    
    if len(dataset) == 0:
        print("❌ Dataset empty. Skipping training.")
        return

    # Check sample to determine dimensions
    sample = dataset[0] # [Time, Nodes, Features]
    seq_len, num_nodes, num_features = sample.shape
    
    print(f"📊 Dataset Info: {len(dataset)} samples.")
    print(f"   Shape: {seq_len} TimeSteps x {num_nodes} Nodes x {num_features} Features")
    
    # 2. Initialize Model
    # NeuralDSCM expects latent_dim. 
    # Multi-Head Attention: 4 Heads.
    model = NeuralDSCM(latent_dim=num_features, num_heads=4)
    
    # 3. Initialize Trainer
    trainer = CausalTrainer(model, dataset, learning_rate=1e-3, sparsity_scheduler=LossWeightScheduler(0.1, 0.01, 100))
    
    # 4. Training Loop (Mock)
    print("🏋️‍♀️  Running 5 Training Epochs...")
    
    epochs = 5
    
    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0
        
        for batch in trainer.loader:
            # batch is [Batch, Time, Nodes, Features]
            
            # Prepare Query Times
            t_span = torch.linspace(0, seq_len-1, seq_len)
            
            loss = trainer.train_step(t_span, batch)
            epoch_loss += loss
            batch_count += 1
            
        avg_loss = epoch_loss / batch_count
        print(f"   Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
        
    print("✅ Semantic Training Verified.")
    
    # 5. Save Model and Generate Whitepaper Artifacts
    torch.save(model.state_dict(), "model_semantic.pth")
    print("💾 Model saved to model_semantic.pth")
    
    try:
        from src.tools.whitepaper_plots import plot_causal_discovery, plot_counterfactual
        print("🎨 Generating Semantic Whitepaper Plots...")
        plot_causal_discovery(model, save_path="paper_fig3_semantic_discovery.png")
        plot_counterfactual(model, dataset, event_idx=0, save_path="paper_fig4_semantic_counterfactual.png")
    except Exception as e:
        print(f"⚠️ Could not generate plots: {e}")

if __name__ == "__main__":
    main()
