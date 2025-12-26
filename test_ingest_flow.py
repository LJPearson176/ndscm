from src.bridge import SemanticIngestor
import logging

# Mute standard logs
logging.basicConfig(level=logging.ERROR)

def test_ingest():
    print("Initializing Ingestor...")
    # No keys needed for basic GDELT/Arxiv fetch
    ingestor = SemanticIngestor(use_mock=True) 
    
    print("\n--- Testing 'Global Economy' (Should trigger GDELT) ---")
    news = ingestor.aggregator.get_aggregated_news("Global Economy")
    print(news[:500]) # Print first 500 chars to check sources
    
    print("\n--- Testing 'Causal Inference' (Should trigger Arxiv) ---")
    news_tech = ingestor.aggregator.get_aggregated_news("Causal Inference")
    print(news_tech[:500])

if __name__ == "__main__":
    test_ingest()
