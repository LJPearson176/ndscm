
import torch
import numpy as np
from src.dynamics import NeuralDSCM
from src.bridge import SemanticIngestor, CausalEvent
from src.surgery import GraphSurgeon

def main():
    print("🚀 Starting End-to-End Semantic Inference Test...")
    
    # 1. Load the Semantic Model
    LATENT_DIM = 16
    NUM_HEADS = 4
    MODEL_PATH = "model_semantic.pth"
    
    # Macro Ontology (Matches Training Data)
    # Macro Ontology (Matches Expanded 10-Node Schema)
    ONTOLOGY = {
        "Shipping": 0,
        "Gas": 1,
        "CPI": 2,
        "Fed_Funds": 3,
        "Yield_10Y": 4,
        "VIX": 5,
        "Housing": 6,
        "Unemployment": 7,
        "Tech_Supply": 8,
        "News": 9
    }
    
    print(f"📥 Loading Model from {MODEL_PATH}...")
    model = NeuralDSCM(LATENT_DIM, num_heads=NUM_HEADS)
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
        print("✅ Model Weights Loaded.")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # 2. Setup Ingestor
    ingestor = SemanticIngestor(use_mock=True)
    ingestor.ontology = ONTOLOGY
    # Note: ingestor.linker is already auto-loaded
    
    # 3. Define a Test Scenario
    # Scenario: A report about rising oil prices due to a spill.
    # Expected: Linking to "Gas" or "Shipping" and predicting an impact.
    input_text = "Oil tanker spill in the Atlantic causes major delays and fears of rising fuel costs."
    print(f"\n📰 Incoming Intel: '{input_text}'")
    
    # 4. Ingest & Link
    # Mock LLM Output for this specific test case if API not present
    # We'll rely on the default mock or inject one
    # Let's inject a mock 'raw' LLM response that requires Linking
    ingestor.llm.extract_causal_events = lambda text, schema: [{
        "source_node": "Atlantic Spill", # Ambiguous
        "target_node": "Fuel Cost",      # Ambiguous
        "interaction_type": "Excitatory",
        "magnitude": 0.5,
        "description": "Spill raises prices"
    }]
    
    events = ingestor.ingest(input_text)
    
    if not events:
        print("❌ No events parsed.")
        return
        
    event = events[0]
    print(f"🔗 Resolved Event: {event.source_node} -> {event.target_node} (Mag: {event.magnitude})")
    
    # 5. Run Counterfactual Simulation
    # Baseline: Z=0
    z0 = torch.zeros(1, len(ONTOLOGY), LATENT_DIM)
    t_span = torch.linspace(0, 7, 7) # 7 Days forecast
    
    # Reality (With Event)
    z_event = GraphSurgeon.apply_intervention(z0.clone(), event, ingestor)
    
    # We need to simulate
    # But wait, GraphSurgeon modifies 'z'. In Semantic space, 'event' magnitude 
    # might need to be projected if the model expects embeddings?
    # Currently GraphSurgeon adds magnitude to index 0 of the vector.
    # For 'News' (Node 3), it should ideally update the EMBEDDING slots.
    # But for 'Gas' (Node 1), index 0 is valid (Scalar).
    
    pred_base = model.solve(z0, t_span, method='euler')
    pred_shock = model.solve(z_event, t_span, method='euler')
    
    # Check divergence on Target Node
    target_idx = ingestor.get_index(event.target_node)
    
    base_val = pred_base[0, -1, target_idx, 0].item()
    shock_val = pred_shock[0, -1, target_idx, 0].item()
    
    print(f"\n🔮 Prediction (Day 7) for {event.target_node}:")
    print(f"   Baseline: {base_val:.4f}")
    print(f"   With Shock: {shock_val:.4f}")
    print(f"   Impact: {shock_val - base_val:.4f}")
    
    if abs(shock_val - base_val) > 0.0001:
        print("✅ Causal Ripple Detected.")
    else:
        print("⚠️ No impact detected. (Model might imply independence or near-zero weight)")

if __name__ == "__main__":
    main()
