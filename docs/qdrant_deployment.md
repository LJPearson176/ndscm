"""
Qdrant Production Deployment Guide for MAH-NDSCM v2.0
Full vector database setup for crisis pattern memory.
"""

# Qdrant Deployment Configuration
# Qdrant is Apache 2.0 licensed

## Step 1: Install Qdrant (macOS)
```bash
# Using Docker (recommended)
docker run -p 6333:6333 -p 6334:6334 \
    -v $(pwd)/qdrant_storage:/qdrant/storage:z \
    qdrant/qdrant

# Or using Homebrew
brew install qdrant
```

## Step 2: Verify Installation
```bash
curl http://localhost:6333/
# Should return Qdrant version info
```

## Step 3: Create N-DSCM Collection
```python
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient(host="localhost", port=6333)

# Create crisis intervention collection
client.create_collection(
    collection_name="crisis_interventions",
    vectors_config=VectorParams(size=64, distance=Distance.COSINE)
)

# Create causal pattern collection  
client.create_collection(
    collection_name="causal_patterns",
    vectors_config=VectorParams(size=128, distance=Distance.COSINE)
)

# Create news embedding collection
client.create_collection(
    collection_name="news_embeddings",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)
```

## Step 4: Production Deployment (Docker Compose)
```yaml
# docker-compose.yml
version: '3.8'
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"  # HTTP API
      - "6334:6334"  # gRPC API
    volumes:
      - ./qdrant_storage:/qdrant/storage
    environment:
      - QDRANT__SERVICE__GRPC_PORT=6334
    restart: always
```

## Step 5: Configure Persistence
```yaml
# qdrant_config.yaml
storage:
  storage_path: /qdrant/storage
  
service:
  max_request_size_mb: 32
  
cluster:
  enabled: false  # Single node for now
```

## Step 6: Backup Strategy
```bash
# Create snapshot
curl -X POST http://localhost:6333/collections/crisis_interventions/snapshots

# Download snapshot
curl -O http://localhost:6333/collections/crisis_interventions/snapshots/snapshot_name.snapshot

# Restore from snapshot
curl -X PUT http://localhost:6333/collections/crisis_interventions/snapshots/upload \
  -F 'snapshot=@snapshot_name.snapshot'
```

## Integration with MAH-NDSCM
```python
# src/memory/qdrant_client.py
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams
import os

class MAHMemory:
    """Production Qdrant client for MAH-NDSCM."""
    
    def __init__(self):
        # Use environment variable for production
        host = os.getenv('QDRANT_HOST', 'localhost')
        port = int(os.getenv('QDRANT_PORT', 6333))
        
        self.client = QdrantClient(host=host, port=port)
        self._ensure_collections()
    
    def _ensure_collections(self):
        """Create collections if they don't exist."""
        collections = {
            "crisis_interventions": 64,
            "causal_patterns": 128,
            "news_embeddings": 384
        }
        
        for name, dim in collections.items():
            try:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
                )
                print(f"✅ Created collection: {name}")
            except:
                print(f"ℹ️  Collection exists: {name}")
```

## Scaling to Cluster (Future)
```yaml
# For distributed deployment
version: '3.8'
services:
  qdrant-node1:
    image: qdrant/qdrant:latest
    environment:
      - QDRANT__CLUSTER__ENABLED=true
      - QDRANT__CLUSTER__NODE_ID=1
    ports:
      - "6333:6333"
      
  qdrant-node2:
    image: qdrant/qdrant:latest
    environment:
      - QDRANT__CLUSTER__ENABLED=true
      - QDRANT__CLUSTER__NODE_ID=2
      - QDRANT__CLUSTER__PEER=qdrant-node1:6335
    ports:
      - "6433:6333"
```

## Monitoring
```bash
# Check collection info
curl http://localhost:6333/collections/crisis_interventions

# Get cluster telemetry
curl http://localhost:6333/telemetry
```

## Performance Tuning
```python
# Optimize search for production
results = client.search(
    collection_name="crisis_interventions",
    query_vector=embedding,
    limit=10,
    search_params={
        "hnsw_ef": 128,  # Higher = more accurate, slower
        "exact": False    # Use approximate search
    }
)
```
