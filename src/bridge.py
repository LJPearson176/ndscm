from dataclasses import dataclass
from typing import Optional, List, Dict

@dataclass
class CausalEvent:
    source_node: str         # The acting entity (e.g., 'Fed_Rates', 'Port_LA')
    target_node: str         # The affected entity (e.g., 'Tech_Stocks', 'Logistics')
    interaction_type: str    # 'Inhibitory' or 'Excitatory'
    magnitude: float         # 0.0 to 1.0 (Impact strength)
    description: str = ""    # Original text trigger

from .intelligence import NewsAggregator, SerperClient, WikiClient, DDGClient, GDELTClient, ArxivClient, SemanticScholarClient
from .llm import LLMClient

from .nlp.entity import EntityLinker

class SemanticIngestor:
    """
    Parses unstructured text into CausalEvent tuples.
    Acts as the 'LLM' Bridge.
    """
    def __init__(self, serper_key: str = None, api_key: str = None, use_mock: bool = False):
        self.use_mock = use_mock # Now controls LLM usage vs Hardcoded
        
        # Setup Cognitive Core (accepts OpenAI or Gemini key)
        self.llm = LLMClient(api_key=api_key)
        
        # Setup Entity Linker (Zero-Shot Grounding)
        self.linker = EntityLinker()
        
        # Setup Intelligence
        providers = []
        if serper_key:
            providers.append(SerperClient(serper_key))
        
        # High-Fidelity Sources
        providers.append(GDELTClient())
        providers.append(ArxivClient())
        providers.append(SemanticScholarClient())

        # Fallbacks
        providers.append(WikiClient())
        providers.append(DDGClient()) # Now enabled
        
        self.aggregator = NewsAggregator(providers)
        
        # Mapping from node names to indices (Dynamic Ontology)
        # Matches Expanded Macro Schema (10 Nodes)
        self.ontology = {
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
        self.next_idx = 10

    def fetch_live_events(self, topic: str) -> List[CausalEvent]:
        """
        Fetches live news on a topic and parses it.
        """
        print(f"[Ingestor] Searching news for: {topic}...")
        news_text = self.aggregator.get_aggregated_news(topic)
        print(f"[Ingestor] Found Intelligence:\n{news_text[:500]}...")
        
        return self.ingest(news_text)

    def ingest(self, news_text: str) -> List[CausalEvent]:
        # Use LLM Client
        raw_events = self.llm.extract_causal_events(news_text, self.ontology)
        
        events = []
        known_nodes = list(self.ontology.keys())
        
        for r in raw_events:
            try:
                # Ground the entities
                raw_source = r.get("source_node", "Unknown")
                raw_target = r.get("target_node", "Unknown")
                
                # Link to Ontology
                source_linked, score_s = self.linker.link_entity(raw_source, known_nodes)
                target_linked, score_t = self.linker.link_entity(raw_target, known_nodes)
                
                print(f"🔗 Linking: '{raw_source}' -> '{source_linked}' (Score: {score_s:.2f})")
                print(f"🔗 Linking: '{raw_target}' -> '{target_linked}' (Score: {score_t:.2f})")
                
                events.append(CausalEvent(
                    source_node=source_linked,
                    target_node=target_linked,
                    interaction_type=r.get("interaction_type", "Excitatory"),
                    magnitude=float(r.get("magnitude", 0.1)),
                    description=r.get("description", "")
                ))
            except Exception as e:
                print(f"Error parsing event json: {e}")
                
        return events

    def register_node(self, node_name: str) -> int:
        """Dynamic Ontology: Grows the brain."""
        if node_name not in self.ontology:
            self.ontology[node_name] = self.next_idx
            self.next_idx += 1
        return self.ontology[node_name]
    
    def get_index(self, node_name: str) -> int:
        return self.ontology.get(node_name, -1)
