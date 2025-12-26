"""
Observer Agent - Data Ingestion & Monitoring
First agent in the MAH-NDSCM workflow.
"""

from typing import Dict
from src.bridge import SemanticIngestor
from src.agents.state import MAHState
import pandas as pd

class ObserverAgent:
    """
    Observes the world by fetching live intelligence.
    
    Role: Data acquisition and initial preprocessing
    Output: Updates state with recent_news and historical_data
    """
    
    def __init__(self, ingestor: SemanticIngestor):
        self.ingestor = ingestor
    
    def __call__(self, state: MAHState) -> MAHState:
        """
        LangGraph node execution.
        
        Args:
            state: Current MAH state
        
        Returns:
            Updated state with fresh data
        """
        print(f"🔭 [Observer] Iteration {state['iteration']}: Fetching intelligence...")
        
        # Fetch live events
        topic = self._select_topic(state['iteration'])
        news_text = self._fetch_news(topic)
        
        # Update state
        state['recent_news'] = news_text
        state['last_agent'] = 'observer'
        state['workflow_stage'] = 'observe'
        
        print(f"🔭 [Observer] Collected {len(news_text)} chars of intelligence")
        
        return state
    
    def _select_topic(self, iteration: int) -> str:
        """Rotate topics for diversity."""
        topics = [
            "Global Economy",
            "Central Bank Policy", 
            "Trade Wars",
            "Energy Markets",
            "Supply Chain",
            "Geopolitical Tensions"
        ]
        return topics[iteration % len(topics)]
    
    def _fetch_news(self, topic: str) -> str:
        """Fetch aggregated news."""
        events = self.ingestor.fetch_live_events(topic)
        # Aggregate event descriptions
        texts = [e.description for e in events if e.description]
        return "\n".join(texts[:20])  # Top 20 events
