
import torch
import numpy as np
from src.dynamics import NeuralDSCM
from src.bridge import SemanticIngestor, CausalEvent
from src.surgery import GraphSurgeon

def main():
    print("🚀 Starting Liquidity Crisis Stress Test (Shadow Banking Collapse)...")
    
    # 1. Load 50-Node Model
    LATENT_DIM = 16
    NUM_HEADS = 4
    MODEL_PATH = "model_semantic.pth"
    NUM_NODES = 50
    
    # 50-Node Ontology (Must match Dashboard/Ingest)
    ONTOLOGY = {
        "News": 0, "CPI": 1, "PCE": 2, "Wage": 3, "ImpPx": 4, "PPI": 5,
        "Oil": 6, "Gas": 7, "NatG": 8,
        "Ship": 9, "Tech": 10, "Auto": 11, "Cop": 12,
        "Fed": 13, "10Y": 14, "2Y": 15, "M2": 16, "FedA": 17, "Sprd": 18, "DXY": 19,
        "Unemp": 20, "Hous": 21, "Home": 22, "Ret": 23, "IndP": 24,
        "VIX": 25, "Sent": 26,
        "Yuan": 27, "Euro": 28, "Yen": 29,
        "Food": 30, "Break": 31, "JOL": 32, "RRP": 33, "Prime": 34, "Save": 35, "Cap": 36, "BTC": 37, "Strs": 38, "Biz": 39, "Mort": 40,
        "Clm": 41, "Part": 42, "Temp": 43,
        "Exp": 44, "Imp": 45, "Prmt": 46, "Inv": 47, "Veh": 48, "Dur": 49
    }
    
    model = NeuralDSCM(latent_dim=LATENT_DIM, num_heads=NUM_HEADS)
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
        print("✅ Model Loaded.")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    ingestor = SemanticIngestor(use_mock=True)
    ingestor.ontology = ONTOLOGY
    
    # 2. Inject Scenario: Crypto Insolvency
    # Use terminology that exists in the Schema for better Zero-Shot linking
    # "Bitcoin" (BTC) and "Financial Stress" (Strs)
    headline = "Major Bitcoin exchange collapses due to severe Financial Stress."
    print(f"\n📉 Injecting Trigger: '{headline}'")
    
    # Mock LLM Grounding specific for this test
    # Bypass Bridge for Precision Stress Test
    # We want to test the DYNAMICS, not the Linker here.
    event = CausalEvent(
        source_node="Strs", # Financial Stress
        target_node="BTC",  # Bitcoin
        interaction_type="Inhibitory",
        magnitude=0.9,
        description="Manual Injection"
    )
    print(f"🔗 Force-Linked Event: {event.source_node} -> {event.target_node} (Mag: {event.magnitude})")
    # Mock return list
    events = [event]
    print(f"🔗 Linked Event: {event.source_node} -> {event.target_node} (Mag: {event.magnitude})")
    
    # 3. Simulation (30 Days)
    z0 = torch.zeros(1, NUM_NODES, LATENT_DIM)
    t_span = torch.linspace(0, 30, 30) 
    
    # Apply Shock
    z_shock = GraphSurgeon.apply_intervention(z0.clone(), event, ingestor)
    
    # Solve with Sharpened Attention (Temp=0.1)
    # This reduces "Over-Smoothing" and makes the model decisive.
    temp = 0.1
    traj_shock = model.solve(z_shock, t_span, method='euler', temperature=temp) 
    traj_base = model.solve(z0, t_span, method='euler', temperature=temp)
    
    # 4. Measure Transmission
    # Indices: BTC=37, Strs=38, Sprd=18, Fed=13
    idx_btc = 37
    idx_strs = 38
    idx_sprd = 18
    idx_fed = 13
    
    btc_delta = traj_shock[-1, 0, idx_btc, 0] - traj_base[-1, 0, idx_btc, 0]
    strs_delta = traj_shock[-1, 0, idx_strs, 0] - traj_base[-1, 0, idx_strs, 0]
    sprd_delta = traj_shock[-1, 0, idx_sprd, 0] - traj_base[-1, 0, idx_sprd, 0]
    fed_delta = traj_shock[-1, 0, idx_fed, 0] - traj_base[-1, 0, idx_fed, 0]
    
    print("\n📊 30-Day Transmission Analysis:")
    print(f"   BTC Impact (Liquidity Drain): {btc_delta:.4f}")
    print(f"   Fin_Stress (Systemic Risk):   {strs_delta:.4f}")
    print(f"   Spreads (Corporate Fear):     {sprd_delta:.4f}")
    print(f"   Fed Funds (Policy Reaction):  {fed_delta:.4f}")
    
    # Validation logic
    if strs_delta > 0 and sprd_delta > 0:
        print("✅ Transmission Confirmed: Contagion spread to Financial System.")
        if fed_delta < 0:
            print("✅ Policy Pivot Confirmed: Fed cutting rates.")
        elif fed_delta == 0:
             print("⚠️ Policy Pivot Neutral (Fed watching).")
    else:
        print("⚠️ Transmission Weak. Check causal connectivity.")

if __name__ == "__main__":
    main()
