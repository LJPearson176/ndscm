
from src.bridge import SemanticIngestor

def main():
    print("🚀 Testing Semantic Entity Linking...")
    
    ingestor = SemanticIngestor(use_mock=True)
    
    # Simulate unstructured text that uses synonyms
    # "Longshoremen" -> Should map to "Port_LA" or "Logistics"
    # "Cost of goods" -> Should map to "Price_Inflation"
    fake_news = """
    Reports indicate that the Longshoremen Union is halting operations at the docks.
    This is expected to drastically increase the cost of goods next month.
    """
    
    # Mock the LLM Output because we might not have an API key set, 
    # but we want to test the LINKER.
    # We will inject a mock return for ingestor.llm.extract_causal_events if needed,
    # or rely on the LLMClient fallback if implemented.
    # Checking LLMClient source... it seems to rely on API key or return empty/mock.
    
    # Let's manually inject the raw dict that an LLM *would* return
    raw_event_from_llm = [
        {
            "source_node": "The Docks",  # Ambiguous
            "target_node": "Cost of Living", # Ambiguous
            "interaction_type": "Excitatory",
            "magnitude": 0.8,
            "description": "Strike raises costs"
        }
    ]
    
    # We need to test the linking logic inside `ingest`. 
    # Since `ingest` calls `llm.extract_causal_events`, let's mock that method.
    ingestor.llm.extract_causal_events = lambda text, schema: raw_event_from_llm
    
    print(f"📝 Input Text: '{fake_news.strip()}'")
    print("🤖 LLM Extraction (Mock): Source='The Docks', Target='Cost of Living'")
    
    events = ingestor.ingest(fake_news)
    
    print("\n✅ Resulting Causal Events (Canonical):")
    for e in events:
        print(f"  - {e.source_node} -> {e.target_node} [{e.interaction_type}]")
        
    # Validation
    # "The Docks" -> "Port_LA" (Ideally)
    # "Cost of Living" -> "Price_Inflation" or "Consumer_Demand"
    
    assert e.source_node in ingestor.ontology, "Source node not in ontology!"
    assert e.target_node in ingestor.ontology, "Target node not in ontology!"
    print("\n🎉 Grounding Successful!")

if __name__ == "__main__":
    main()
