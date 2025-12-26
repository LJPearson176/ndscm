from src.data import MacroCausalDataset
import torch

def test_macro_adapter():
    print("🧪 Testing Macro Data Adapter...")
    
    # 1. Initialize
    dataset = MacroCausalDataset(window_size=30, predict_horizon=7)
    
    if len(dataset) == 0:
        print("❌ Dataset empty. Run ingest_macro.py first?")
        return
        
    # 2. Check Shape
    sample = dataset[0]
    print(f"Sample Shape: {sample.shape}")
    
    # Expected: [Time=37, Nodes=4, Feat=1]
    assert sample.shape == (37, 4, 1), f"Unexpected shape {sample.shape}"
    
    print("✅ Macro Adapter Verified.")
    
    # Optional: Check Normalization statistics
    print(f"Mean: {sample.mean()}, Std: {sample.std()}")

if __name__ == "__main__":
    test_macro_adapter()
