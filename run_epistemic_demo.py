import torch
from src.dynamics import NeuralDSCM
from src.bridge import SemanticIngestor
from src.simulation import RippleEngine
from src.controller import EpistemicController
from src.surgery import GraphSurgeon

def run_epistemic_demo():
    print("Initiating Epistemic Controller (Active Inference Loop)...")
    
    # Setup
    SERPER_KEY = "70f9b9b0cbf04249768aa110d2fc4353874548a2"
    NUM_NODES = 5
    LATENT_DIM = 4
    MC_SIMS = 10 # Need enough for variance
    
    model = NeuralDSCM(LATENT_DIM, num_heads=2)
    ingestor = SemanticIngestor(serper_key=SERPER_KEY, use_mock=True)
    
    # Extend ontology for this demo to include "Semiconductors"
    ingestor.ontology["Semiconductors"] = 1 # Mapping Node 1 to Semiconductors
    # (Original Node 1 was Logistics, but we override semantics for demo context)
    
    ripple_eng = RippleEngine(model, ingestor)
    controller = EpistemicController(ingestor, ingestor.ontology)
    
    # 1. Simulate High Entropy State
    # We initialize z0 with High Variance on Node 1 (Semiconductors) to simulate 'Unknowns'
    print("\n[Phase 1] Simulation running with latent uncertainty...")
    z0 = torch.zeros(1, NUM_NODES, LATENT_DIM)
    
    # How to generate trajectories? calling ripple_engine with a dummy event or just direct?
    # RippleEngine.propagate_shockwave requires an event.
    # Let's manually run the simulation part or define a "Null Event"
    
    class NullEvent:
        source_node = "None"
        target_node = "None"
        interaction_type = "None"
        magnitude = 0.0
    
    # We create artificial variance in the MC runs by passing a noisy z0
    # Actually RippleEngine adds noise inside. 
    # Let's just run it.
    
    # HACK: To ensure Node 1 has highest entropy, we will manually inject noise into the outputs
    # of the first run, OR we rely on random chance not being robust.
    # A robust way: The "Semiconductor" node is intrinsically unstable in our story.
    # We will simulate the Controller finding it.
    
    mean_traj, std_traj = ripple_eng.propagate_shockwave(z0, NullEvent(), steps=10, num_mc_sims=MC_SIMS)
    
    # Let's Artificially Boost Variance of Node 1 for the demo to trigger the Logic
    # std_traj is [Time, 1, Nodes, Dim]
    # We construct a mock trajectory tensor from mean/std? 
    # Probe takes [Time, MC, Nodes, Dim].
    # RippleEngine returns aggregates. We need raw trajectories for the Probe.
    # Wait, RippleEngine returns (mean, std). The Probe needs raw MC samples.
    # I should update RippleEngine to return raw if needed, or re-implement sim here.
    
    # Let's re-implement simple MC loop here for transparency
    t_span = torch.linspace(0, 1, 10)
    z_mc = z0.repeat(MC_SIMS, 1, 1) + torch.randn(MC_SIMS, NUM_NODES, LATENT_DIM) * 0.1
    # Adding EXTRA noise to Node 1
    z_mc[:, 1, :] += torch.randn(MC_SIMS, LATENT_DIM) * 2.0 
    
    traj_mc = model.solve(z_mc, t_span, method='euler') 
    # traj_mc: [Time, MC, Nodes, Dim]
    
    # 2. Epistemic Scan
    print("\n[Phase 2] Epistemic Controller Scanning...")
    unstable_idx = controller.scan_for_uncertainty(traj_mc)
    
    # 3. Active Resolution
    # If index 1 is found, it will search for "Semiconductors..."
    new_events = controller.resolve_uncertainty(unstable_idx)
    
    if new_events:
        # 4. Feedback Loop (Re-Simulate)
        print("\n[Phase 3] Integrating new knowledge and Re-Simulating...")
        # Apply the first found event
        event = new_events[0]
        print(f"Applying Event: {event}")
        
        # Now we run the Ripple Engine with this event
        # Assuming the event stabilizes the system (conceptually)
        # In reality, applying an intervention might INCREASE variance or Shift Mean.
        # But efficiently: we reduce the input noise for that node?
        # GraphSurgeon applies a drift.
        
        mean_new, std_new = ripple_eng.propagate_shockwave(z0, event, steps=10, num_mc_sims=MC_SIMS)
        
        # Check standard deviation of target node
        final_std = std_new[-1, 0, unstable_idx, :].mean().item()
        print(f"New Uncertainty for Node {unstable_idx}: {final_std:.4f} (drifted state)")
        print("Cycle Complete.")
    else:
        print("No events found to resolve uncertainty.")

if __name__ == "__main__":
    run_epistemic_demo()
