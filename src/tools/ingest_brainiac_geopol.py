"""
Brainiac Geopolitics Ingestor
=============================
Fetches semantic signals for Phase 3 (Geopolitics).
Signals:
1. Taiwan Conflict Risk (Taiwan + Conflict)
2. Trade War Tone (Trade + Tariff + Sanction)
3. Cyber Conflict (Cyberattack + Hack)
"""

import os
import pandas as pd
from src.model.schema_v3_brainiac import BrainiacSchema, Sector
from src.data.sources.gdelt_client_new import GdeltSemanticClient

# --- Semantic Query Mapping ---
# Maps BrainiacSchema Node IDs to GDELT Queries
QUERY_MAP = {
    # Node ID -> Query String
    "CONFLICT_UKR": "(Ukraine OR Russia) AND (War OR Conflict OR Invasion)",
    "CONFLICT_ME": "(Israel OR Gaza OR Iran OR Middle East) AND (War OR Conflict)",
    "TAIWAN_STRAIT": "(Taiwan OR Taipei) AND (Conflict OR Tension OR Invasion OR Navy)",
    "SANCTIONS_IDX": "(Trade War OR Tariff OR Sanction OR Embargo)",
    "EPU_GLOBAL": "(Policy Uncertainty OR Economic Uncertainty)", # Proxy for EPU if not available directly
    # Cyber (Custom Node, maybe map to 'Innovation' or new node)
    # Using 'TAIWAN_STRAIT' and 'SANCTIONS_IDX' as proxies for user request
}

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

from src.model.brainiac_schema_full import SCHEMA

def ingest_geopolitics():
    client = GdeltSemanticClient()
    
    print("🧠 Starting Brainiac Phase 3: Geopolitics Ingestion (GDELT)...")
    
    if "GEOPOL" not in SCHEMA:
        print("❌ GEOPOL sector not found in schema.")
        return

    queries = SCHEMA["GEOPOL"]["queries"]
    
    save_dir = "data/historical/brainiac/geopol"
    ensure_dir(save_dir)
    
    success = 0
    
    for node_id, query_str in queries.items():
        print(f"\n📥 Fetching {node_id} -> Query: '{query_str}'")
        
        # Use simpler keywords for GDELT Wrapper stability if needed or raw query if robust
        # "Taiwan Conflict" worked. "('Taiwan' OR 'Taipei') AND..." might fail again on sum.
        # Let's try raw query, but if it fails, fallback or strip.
        # For now, pass query_str.
        
        # Fetch (2 years lookback mostly, GDELT Doc is efficient)
        start_date = "2022-01-01"
        try:
            df = client.fetch_semantic_signal(query_str, start_date)
            
            if not df.empty:
                # Decide Metric based on Node ID context
                # Risk nodes -> Volume (Intensity) usually better? 
                # Sentiment -> Tone.
                # Brainiac Schema doesn't specify metric type, just query.
                # Heuristic: If "Tone" in ID, use Tone. Else Volume.
                # Or save both? Brainiac nodes are scalar.
                # Given standardizing on 'Intensity' of risk: Volume is safer. 
                # Negative Tone is also risk. 
                # Let's use Volume by default for "X_RISK" nodes.
                
                if "TONE" in node_id:
                    df['value'] = df['tone']
                else:
                    df['value'] = df['volume']
                
                df['series_id'] = node_id
                
                # Drop timezone
                if 'date' in df.columns and df['date'].dt.tz is not None:
                    df['date'] = df['date'].dt.tz_localize(None)
                
                filename = f"{save_dir}/{node_id}.parquet"
                df.to_parquet(filename)
                print(f"   ✅ Saved to {filename} ({len(df)} days)")
                success += 1
            else:
                print(f"   ❌ Failed to fetch {query_str} (Empty)")
        except Exception as e:
            print(f"   ❌ Error fetching {query_str}: {e}")

    print("\n" + "="*60)
    print("Geopol Ingestion Complete")
    print(f"✅ Success: {success}")
    print("="*60)

if __name__ == "__main__":
    ingest_geopolitics()
