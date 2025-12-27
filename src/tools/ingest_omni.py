"""
ingest_omni.py
--------------
The Master Ingestor. Reads 'brainiac_schema_full.py' and orchestrates 
data collection for the entire 250-node simulation.
"""

import yfinance as yf
import pandas as pd
import os
import time
from src.model.brainiac_schema_full import SCHEMA

# Output Directory
DATA_DIR = "data/historical/brainiac/omni"
os.makedirs(DATA_DIR, exist_ok=True)

def ingest_yahoo(sector_name, tickers):
    print(f"📥 [YAHOO] Ingesting {sector_name} ({len(tickers)} nodes)...")
    if not tickers: return
    
    # Bulk Download via yfinance (efficient)
    try:
        # Tickers space separated string
        ticker_str = " ".join(tickers)
        
        # yfinance download returns a MultiIndex DataFrame if >1 ticker
        # [('Adj Close', 'AAPL'), ('Adj Close', 'MSFT')...]
        # or simplified if group_by='ticker'
        # We need 'Adj Close'
        
        print(f"   Fetching: {ticker_str[:50]}...")
        data = yf.download(tickers, start="2020-01-01", progress=False, group_by='column')
        
        # If single ticker, it might be 1D DF
        if len(tickers) == 1:
            data = data['Adj Close'].to_frame()
            data.columns = tickers
        else:
            # Multi-ticker: data['Adj Close'] is the DF we want
            if 'Adj Close' in data:
                data = data['Adj Close']
            elif 'Close' in data: # Fallback
                data = data['Close']
            
        # Save individual parquets
        count = 0
        for ticker in tickers:
            if ticker in data.columns:
                df = data[[ticker]].dropna()
                if not df.empty:
                    # Sanitize filename
                    safe_name = ticker.replace("=", "").replace("-", "_").replace(".", "")
                    path = f"{DATA_DIR}/{sector_name}_{safe_name}.parquet"
                    df = df.rename(columns={ticker: 'value'}) # Standardization
                    df.to_parquet(path)
                    count += 1
                    # print(f"   ✅ {ticker} -> {path}") # Reduce spam for 250 nodes
            else:
                print(f"   ⚠️  Missing data for {ticker}")
        
        print(f"   ✅ Saved {count}/{len(tickers)} parquets for {sector_name}")
        
    except Exception as e:
        print(f"   ❌ Failed to batch download {sector_name}: {e}")

def main():
    print("🧠 BRAINIAC OMNI-INGESTOR: INITIATING...")
    
    for sector, config in SCHEMA.items():
        source = config['source']
        
        if source == "YAHOO":
            nodes = config['nodes']
            ingest_yahoo(sector, nodes)
            # Sleep briefly to be nice to API
            time.sleep(1)
            
        elif source == "FRED":
            # For this Phase, we might skip or reuse existing macro
            # But the user schema has FRED nodes.
            # We'll just log it for now as per instructions.
            print(f"ℹ️  [FRED] {sector} requires 'semantic_ingestor.py' or 'ingest_macro'. Skipping in Omni for now.")
            
        elif source == "GITHUB":
            print(f"ℹ️  [GITHUB] {sector} requires 'ingest_brainiac_codeverse.py'. Run separately.")
            
        elif source == "GDELT":
            print(f"ℹ️  [GDELT] {sector} requires 'ingest_brainiac_geopol.py'. Run separately.")
            
    print("\n✅ Omni-Ingestion Complete.")

if __name__ == "__main__":
    main()
