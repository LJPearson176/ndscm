from src.llm import LLMClient
import logging
import time

# Configure logging to see retry warnings
logging.basicConfig(level=logging.INFO)

def test_llm_retry():
    print("Initializing LLMClient...")
    # Should default to "gemini-2.0-flash-exp" now
    client = LLMClient(provider="gemini")
    
    print(f"Model: {client.model}")
    
    text = "The Federal Reserve raised interest rates by 0.25%, causing a dip in tech stocks."
    ontology = {"Fed_Funds": 0, "Tech_Supply": 1}
    
    print("\nExtracting events (Real Call)...")
    start = time.time()
    events = client.extract_causal_events(text, ontology)
    duration = time.time() - start
    
    print(f"Extraction took {duration:.2f}s")
    print(f"Events Found: {len(events)}")
    for e in events:
        print(f" - {e}")

if __name__ == "__main__":
    test_llm_retry()
