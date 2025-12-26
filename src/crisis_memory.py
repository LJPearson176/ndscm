from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import torch
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass
import hashlib

# Define InterventionEvent locally to avoid circular import
@dataclass
class InterventionEvent:
    """Represents a discrete intervention event."""
    time: float
    type: str
    magnitude: float
    target_nodes: List[int]
    description: str = ""

class CrisisMemory:
    """
    Vector database for storing and retrieving crisis intervention patterns.
    
    Each crisis is embedded as a vector capturing:
    - State volatility pattern
    - Intervention type and magnitude
    - Effectiveness (did it stabilize the system?)
    """
    
    def __init__(self, collection_name: str = "crisis_interventions", 
                 vector_dim: int = 64, use_memory: bool = True):
        """
        Args:
            collection_name: Qdrant collection name
            vector_dim: Embedding dimension
            use_memory: If True, use in-memory mode (for testing)
        """
        self.collection_name = collection_name
        self.vector_dim = vector_dim
        
        # Initialize Qdrant client
        if use_memory:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(host="localhost", port=6333)
        
        # Create collection
        try:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE)
            )
            print(f"📊 Created Qdrant collection: {collection_name}")
        except Exception as e:
            print(f"📊 Qdrant collection exists or error: {e}")
    
    def embed_crisis(self, event: InterventionEvent, 
                     state_before: torch.Tensor,
                     state_after: torch.Tensor) -> np.ndarray:
        """
        Convert crisis event to embedding vector.
        
        Args:
            event: InterventionEvent object
            state_before: System state before intervention [N, D]
            state_after: System state after intervention [N, D]
        
        Returns:
            Embedding vector [vector_dim]
        """
        # Extract features
        volatility_before = state_before.std().item()
        volatility_after = state_after.std().item()
        effectiveness = (volatility_before - volatility_after) / (volatility_before + 1e-6)
        
        # Create feature vector
        features = [
            event.time,
            event.magnitude,
            volatility_before,
            volatility_after,
            effectiveness,
            len(event.target_nodes),
            hash(event.type) % 100 / 100.0,  # Normalized type hash
        ]
        
        # Pad to vector_dim
        embedding = np.zeros(self.vector_dim)
        embedding[:len(features)] = features
        
        # Add state statistics
        state_stats = torch.cat([
            state_before.mean(dim=0),
            state_before.std(dim=0),
            state_after.mean(dim=0)
        ]).numpy()
        
        embedding[len(features):len(features)+len(state_stats)] = state_stats[:self.vector_dim-len(features)]
        
        return embedding
    
    def store_crisis(self, event: InterventionEvent,
                    state_before: torch.Tensor,
                    state_after: torch.Tensor) -> str:
        """
        Store crisis event in vector database.
        
        Returns:
            point_id: Unique ID for stored event
        """
        # Create embedding
        vector = self.embed_crisis(event, state_before, state_after)
        
        # Generate unique ID
        point_id = hashlib.md5(f"{event.time}_{event.type}_{event.magnitude}".encode()).hexdigest()
        
        # Store in Qdrant
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload={
                        "time": event.time,
                        "type": event.type,
                        "magnitude": event.magnitude,
                        "description": event.description
                    }
                )
            ]
        )
        
        return point_id
    
    def recall_similar_crises(self, current_state: torch.Tensor,
                              top_k: int = 5) -> List[Tuple[str, float, dict]]:
        """
        Retrieve similar past crises based on current state.
        
        Args:
            current_state: Current system state [N, D]
            top_k: Number of similar crises to retrieve
        
        Returns:
            List of (point_id, similarity_score, payload)
        """
        # Create query embedding (use current state statistics)
        query = np.zeros(self.vector_dim)
        state_stats = torch.cat([
            current_state.mean(dim=0),
            current_state.std(dim=0)
        ]).numpy()
        query[:len(state_stats)] = state_stats[:self.vector_dim]
        
        # Search Qdrant
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query.tolist(),
            limit=top_k
        )
        
        return [(r.id, r.score, r.payload) for r in results]


# Example usage
if __name__ == "__main__":
    torch.manual_seed(42)
    
    # Create memory
    memory = CrisisMemory(vector_dim=64, use_memory=True)
    
    # Simulate some crisis events
    for i in range(5):
        event = InterventionEvent(
            time=float(i),
            type="rate_cut" if i % 2 == 0 else "stimulus",
            magnitude=0.1 * (i + 1),
            target_nodes=[0, 1, 2],
            description=f"Test crisis {i}"
        )
        
        state_before = torch.randn(10, 4) * (2 + i * 0.5)
        state_after = torch.randn(10, 4) * (1 + i * 0.3)
        
        point_id = memory.store_crisis(event, state_before, state_after)
        print(f"✅ Stored crisis {i}: {point_id[:8]}...")
    
    # Recall similar crises
    current_state = torch.randn(10, 4) * 2.5
    similar = memory.recall_similar_crises(current_state, top_k=3)
    
    print(f"\n🔍 Top 3 similar past crises:")
    for i, (pid, score, payload) in enumerate(similar, 1):
        print(f"  {i}. Score: {score:.3f} - {payload['description']}")
    
    print("\n🎉 Qdrant vector memory functional!")
