import torch
import os
from src.dynamics import NeuralDSCM
from src.bridge import SemanticIngestor, CausalEvent
from src.simulation import RippleEngine
from src.controller import EpistemicController
from src.surgery import GraphSurgeon

def run_cognitive_demo():
    print("Initiating Cognitive Core (LLM-Driven active inference)...")
    
    # Check for OpenAI/Gemini Key
    # Hardcoded Gemini Key from user for demo
    GEMINI_KEY = "AIzaSyCuSCXQ354G8SHXp0o16kgwbILPcCm-Z7Y"
    
    API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY") or GEMINI_KEY
    
    if not API_KEY:
        print("⚠️  No API_KEY found. System will fallback to Mock Logic but use the new architecture.")
    else:
        print(f"✅ API Key detected ({API_KEY[:5]}...). Running with Real Cognitive Core.")
        
    SERPER_KEY = "70f9b9b0cbf04249768aa110d2fc4353874548a2"
    
    # Initialize with LLM
    ingestor = SemanticIngestor(serper_key=SERPER_KEY, api_key=API_KEY, use_mock=False)
    
    # Define Complex Ontology to test LLM semantic mapping
    ingestor.ontology = {
        "TSMC_Production": 0,
        "GPU_Supply": 1,
        "AI_Model_Training_Cost": 2,
        "Tech_Stock_Valuation": 3
    }
    ingestor.rev_ontology = {v: k for k, v in ingestor.ontology.items()}
    
    controller = EpistemicController(ingestor, ingestor.ontology)
    
    # 1. Simulate "Query Generation"
    target_node = "TSMC_Production"
    print(f"\n[Cognition Test 1] Generating Inquiry for '{target_node}'...")
    queries = controller.generate_queries(target_node)
    print(f"Generated Queries: {queries}")
    
    # 2. Simulate "Event Extraction" (Ingestion)
    # We feed it a complex news snippet that requires understanding
    complex_news = """
    Reports confirm that the massive earthquake in Taiwan has halted 40% of semiconductor fabrication at major foundries.
    Analysts predict a 6-month delay in advanced chips, which will likely skyrocket the cost of training large foundation models.
    """
    print(f"\n[Cognition Test 2] Extracting Events from Text:\n'{complex_news.strip()}'")
    events = ingestor.ingest(complex_news)
    
    for i, e in enumerate(events):
        print(f"Event {i+1}: {e.source_node} -> {e.target_node} ({e.interaction_type}, Mag={e.magnitude})")
        print(f"   Desc: {e.description}")
        
    # 3. Simulate "Hypothesis Generation"
    print(f"\n[Cognition Test 3] Generating Scientific Hypothesis via LLM...")
    # Mock Simulation output
    dummy_event = events[0] if events else CausalEvent("Earthquake", "Chip_Supply", "Inhibitory", 0.8, "Massive Quake")
    dummy_change = -0.65
    dummy_uncertainty = 0.12
    
    hypothesis = ingestor.llm.generate_hypothesis(dummy_event.description, dummy_change, dummy_uncertainty)
    print(f"LLM Hypothesis:\n'{hypothesis}'")

if __name__ == "__main__":
    run_cognitive_demo()
