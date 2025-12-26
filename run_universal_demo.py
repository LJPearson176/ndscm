import torch
from src.dynamics import NeuralDSCM
from src.bridge import SemanticIngestor
from src.simulation import RippleEngine
from src.journal import EpistemicJournal

def run_universal_demo():
    print("Initiating Universal N-DSCM (Event-Driven Causal Twinning)...")
    
    # 1. Setup Environment
    # Ontology has 5 initial nodes (Port_LA...Price_Inflation)
    # We initialize Latent State for 5 nodes
    NUM_NODES = 5
    LATENT_DIM = 4
    MC_SIMS = 5
    
    model = NeuralDSCM(LATENT_DIM, num_heads=2)
    ingestor = SemanticIngestor(use_mock=True)
    ripple_eng = RippleEngine(model, ingestor)
    journal = EpistemicJournal()
    
    # Initial State (Steady State)
    z0 = torch.zeros(1, NUM_NODES, LATENT_DIM)
    
    # 2. Ingest News
    news_ticker = "BREAKING: A massive strike at the Port of LA has halted 40% of shipments."
    print(f"\n[News Feed]: {news_ticker}")
    
    events = ingestor.ingest(news_ticker)
    for event in events:
        print(f"[Bridge]: Parsed Event -> {event}")
        
        # 3. Propagate Shockwave (Simulation)
        # We look up target index to track
        target_name = event.target_node # Logistics_Throughput
        target_idx = ingestor.get_index(target_name)
        
        print(f"[Ripple Engine]: Simulating {MC_SIMS} parallel universes...")
        mean_traj, std_traj = ripple_eng.propagate_shockwave(z0, event, steps=10, num_mc_sims=MC_SIMS)
        
        # 4. Journaling
        journal.log_simulation(event, mean_traj, std_traj, target_idx)
        
    print("\nUniversal Demo Complete. The system 'read' the news and simulated the physics.")

if __name__ == "__main__":
    run_universal_demo()
