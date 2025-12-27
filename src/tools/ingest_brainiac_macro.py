"""
Brainiac Macro Ingestor (FRED)
==============================
Fetches economic indicators defined in brainiac_schema_full.py
Source: FRED (Federal Reserve Economic Data) via pandas_datareader
"""

import os
import pandas as pd
import pandas_datareader.data as web
from datetime import datetime
from src.model.brainiac_schema_full import SCHEMA

# Output Directory
DATA_DIR = "data/historical/brainiac/macro"
os.makedirs(DATA_DIR, exist_ok=True)

def ingest_macro():
    print("🧠 Starting Brainiac Macro Ingestion (FRED)...")
    
    if "MACRO" not in SCHEMA:
        print("❌ MACRO sector not found in schema.")
        return

    nodes = SCHEMA["MACRO"]["nodes"]
    start_date = datetime(2020, 1, 1)
    end_date = datetime.now()
    
    # Iterate and Fetch
    for node_id, fred_id in nodes.items():
        # Handle Yahoo fallback for DXY/VIX
        if fred_id.startswith("DX") or fred_id.startswith("^"):
            print(f"⏩ Skipping {node_id} (Yahoo Proxy handled by Omni-Ingestor or needs separate handling)")
            # Actually, `ingest_omni.py` handles Yahoo sources. 
            # If these are labeled Source=FRED in schema but valid Yahoo tickers, we should move them to CORP or special list?
            # Schema says "MACRO" source="FRED", but nodes has DXY="DX-Y.NYB". 
            # pandas_datareader can fetch FRED. For Yahoo tickers, use yfinance.
            continue
            
        print(f"📥 Fetching {node_id} (Series: {fred_id})...")
        try:
            # Fetch from FRED
            df = web.DataReader(fred_id, 'fred', start_date, end_date)
            
            # Resample / Forward Fill if monthly/quarterly
            # FRED data often monthly (CPI) or quarterly (GDP).
            # We need Daily for Brainiac Fusion.
            df = df.resample('D').ffill()
            
            # Standardize
            df.columns = ['value']
            df.index.name = 'date'
            
            # Save
            path = f"{DATA_DIR}/{node_id}.parquet"
            df.to_parquet(path)
            print(f"   ✅ Saved to {path}")
            
        except Exception as e:
            print(f"   ❌ Failed to fetch {node_id}: {e}")

    print("\n✅ Macro Ingestion Complete.")

if __name__ == "__main__":
    ingest_macro()
