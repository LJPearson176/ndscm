from src.bridge import SemanticIngestor

def run_news_demo():
    print("Initiating Real-Time Intelligence Demo (Serper/Wiki)...")
    
    # API Key provided by user
    SERPER_KEY = "70f9b9b0cbf04249768aa110d2fc4353874548a2"
    
    # Initialize Ingestor with API Key
    ingestor = SemanticIngestor(serper_key=SERPER_KEY, use_mock=True) # Mock parse, but REAL fetch
    
    # Topic likely to trigger keywords "strike", "supply chain", "oil"
    topics = ["Supply Chain Disruption Port of LA", "Strategic Oil Reserves Release"]
    
    for topic in topics:
        print(f"\n--- Searching Topic: '{topic}' ---")
        events = ingestor.fetch_live_events(topic)
        
        if not events:
            print("No Causal Events detected in news stream.")
        else:
            for event in events:
                print(f"FAILED TO PARSE? No, wait:")
                print(f"DETECTED EVENT: {event}")

if __name__ == "__main__":
    run_news_demo()
