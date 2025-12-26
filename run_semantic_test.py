from src.data import SemanticMacroDataset
import torch

def test_semantic_adapter():
    print("🧠 Testing Semantic Macro Adapter (SBERT)...")
    
    # 1. Initialize (embedding_dim=16)
    dataset = SemanticMacroDataset(window_size=30, predict_horizon=7, embedding_dim=16)
    
    if len(dataset) == 0:
        print("❌ Dataset empty.")
        return
        
    # 2. Check Shape
    sample = dataset[0]
    print(f"Sample Shape: {sample.shape}")
    
    # Expected: [Time=37, Nodes=4, Feat=16]
    assert sample.shape == (37, 4, 16), f"Unexpected shape {sample.shape}"
    
    # 3. Verify Content
    # Node 0 (Econ) should have zeros in pos 1..15
    econ_node = sample[0, 0, :]
    print(f"Econ Node Vector (First 5): {econ_node[:5]}")
    assert torch.all(econ_node[1:] == 0), "Econ node should be zero-padded in semantic slots."
    
    # Node 3 (News) should have non-zeros
    news_node = sample[0, 3, :]
    print(f"News Node Vector (First 5): {news_node[:5]}")
    assert not torch.all(news_node[1:] == 0), "News node should contain embeddings."
    
    print("✅ Semantic Adapter Verified.")

if __name__ == "__main__":
    test_semantic_adapter()
