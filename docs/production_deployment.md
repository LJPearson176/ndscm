"""
MAH-NDSCM v2.0 Production Deployment Checklist
Complete infrastructure setup guide.
"""

# Production Deployment Guide

## Prerequisites
- [ ] Python 3.14+ environment
- [ ] Docker and Docker Compose installed
- [ ] Git repository access
- [ ] Cloud credentials (Wasabi or SeaweedFS)

## Phase 1: Core Dependencies
```bash
cd /Users/ljp176/ndscm
pip install -r requirements.txt
```

Verify installations:
- [ ] PyTorch Geometric 2.7.0
- [ ] gCastle 1.0.4
- [ ] LangGraph 1.0.5
- [ ] Qdrant Client 1.16.2

## Phase 2: Storage Layer

### Option A: Wasabi (Current)
Already configured in `src/tools/cloud.py`
- [ ] Set `WASABI_ACCESS_KEY` environment variable
- [ ] Set `WASABI_SECRET_KEY` environment variable

### Option B: SeaweedFS (Recommended for self-hosted)
```bash
# Start SeaweedFS
docker-compose -f docker/seaweedfs-compose.yml up -d

# Update cloud.py endpoint
# endpoint_url='http://localhost:8333'
```

## Phase 3: Vector Database
```bash
# Start Qdrant
docker run -d -p 6333:6333 \
  -v $(pwd)/qdrant_storage:/qdrant/storage \
  --name ndscm-qdrant \
  qdrant/qdrant

# Verify
curl http://localhost:6333/
```

## Phase 4: Initialize Collections
```bash
python3 -c "
from src.memory.crisis_memory import CrisisMemory
memory = CrisisMemory(use_memory=False)  # Use real Qdrant
print('✅ Qdrant collections initialized')
"
```

## Phase 5: Verify MAH-NDSCM Components
```bash
# Test each phase
python3 verify_phase1.py  # Foundation
python3 verify_phase2.py  # PyG Integration
# python3 verify_phase5.py  # Hierarchical Pooling
# python3 verify_phase6.py  # Event-Driven Dynamics
```

## Phase 6: Start Dashboard
```bash
# Development
streamlit run dashboard.py

# Production (with gunicorn)
pip install gunicorn
gunicorn -b 0.0.0.0:8501 -w 4 dashboard:app
```

## Phase 7: Monitoring Setup
```bash
# Create monitoring script
cat > monitor.sh << 'EOF'
#!/bin/bash
echo "=== N-DSCM System Status ==="
echo "Dashboard: $(curl -s http://localhost:8501/healthz || echo 'DOWN')"
echo "Qdrant: $(curl -s http://localhost:6333/ | jq -r '.version' || echo 'DOWN')"
echo "SeaweedFS: $(curl -s http://localhost:8333/ || echo 'DOWN')"
EOF

chmod +x monitor.sh
```

## Environment Variables
Create `.env` file:
```bash
# LLM Configuration
GEMINI_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here  # Optional

# Storage
WASABI_ACCESS_KEY=your_key
WASABI_SECRET_KEY=your_secret

# Or for SeaweedFS
SEAWEED_ENDPOINT=http://localhost:8333
SEAWEED_ACCESS_KEY=admin_access_key
SEAWEED_SECRET_KEY=admin_secret_key

# Vector Database
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Application
CASTLE_BACKEND=pytorch
```

## Docker Compose (Full Stack)
```yaml
version: '3.8'
services:
  ndscm-app:
    build: .
    ports:
      - "8501:8501"
    environment:
      - QDRANT_HOST=qdrant
      - SEAWEED_ENDPOINT=http://seaweedfs-s3:8333
    depends_on:
      - qdrant
      - seaweedfs-master
    volumes:
      - ./epistemic_journal.json:/app/epistemic_journal.json
    
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage
      
  seaweedfs-master:
    image: chrislusf/seaweedfs:latest
    command: "master -ip=seaweedfs-master"
    ports:
      - "9333:9333"
      
  seaweedfs-volume:
    image: chrislusf/seaweedfs:latest
    command: "volume -mserver=seaweedfs-master:9333"
    depends_on:
      - seaweedfs-master
      
  seaweedfs-s3:
    image: chrislusf/seaweedfs:latest
    command: "s3 -filer=seaweedfs-master:8888"
    ports:
      - "8333:8333"
    depends_on:
      - seaweedfs-master

volumes:
  qdrant_data:
```

## Health Checks
```python
# health_check.py
import requests
import sys

def check_services():
    checks = {
        "Qdrant": "http://localhost:6333/",
        "SeaweedFS": "http://localhost:8333/",
        "Dashboard": "http://localhost:8501/_stcore/health"
    }
    
    all_healthy = True
    for name, url in checks.items():
        try:
            r = requests.get(url, timeout=2)
            status = "✅" if r.status_code == 200 else "❌"
            print(f"{status} {name}")
        except:
            print(f"❌ {name}")
            all_healthy = False
    
    return 0 if all_healthy else 1

if __name__ == "__main__":
    sys.exit(check_services())
```

## Backup Strategy
```bash
# Daily backup script
#!/bin/bash
DATE=$(date +%Y%m%d)

# Backup Qdrant
curl -X POST http://localhost:6333/collections/crisis_interventions/snapshots
# Download and save snapshot

# Backup epistemic journal (already on S3)
# Automatic via src/journal.py

# Backup model weights (already on S3)
# Automatic via src/tools/cloud.py
```

## License Compliance Verification
```bash
pip-licenses --format=markdown > docs/licenses.md

# Verify no AGPL/GPL
grep -i "gpl" docs/licenses.md && echo "⚠️  GPL found!" || echo "✅ All permissive"
```

## Deployment Checklist
- [ ] All dependencies installed
- [ ] Storage layer (Wasabi or SeaweedFS) configured
- [ ] Qdrant running and collections created
- [ ] Environment variables set
- [ ] Health checks passing
- [ ] Backup strategy in place
- [ ] License compliance verified
- [ ] Dashboard accessible
- [ ] S3 persistence working
- [ ] Multi-agent workflow tested

**System Ready for Production! 🚀**
