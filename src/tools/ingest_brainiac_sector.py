"""
Brainiac Sector Ingestor
========================
Fetches historical data for the new V3 Sectors (Corporate, Energy, Crypto, Bio)
using the Yahoo Finance Client.

Maps Schema IDs -> Yahoo Tickers.
Saves to data/historical/brainiac/{sector}/{node_id}.parquet
"""

import os
import pandas as pd
from src.model.schema_v3_brainiac import BrainiacSchema, Sector
from src.data.sources.yahoo_finance_client import YahooFinanceClient

# --- Ticker Mapping ---
# Maps BrainiacSchema Node IDs to Yahoo Finance Tickers
TICKER_MAP = {
    # --- VI. Corporate ---
    "NVDA_PRICE": "NVDA",
    "MSFT_PRICE": "MSFT",
    "TSMP_PRICE": "TSM",      # TSMC ADR
    "XOM_PRICE": "XOM",
    "GLEN_PRICE": "GLNCY",    # Glencore ADR
    "LMT_PRICE": "LMT",
    
    # --- IV. Energy ---
    "OIL_BRENT": "BZ=F",      # Brent Crude Futures
    "GAS_TTF": "TTF=F",       # Dutch TTF (Verify availability, fallback to UNG/ETFs if needed)
    "GAS_HENRY": "NG=F",      # Henry Hub Nat Gas Futures
    "POWER_GER": "EWG",       # Proxy: MSCI Germany ETF (Power prices hard to get free)
    "POWER_PJM": "XLU",       # Proxy: Utilities Select Sector SPDR (US Power)
    "LITHIUM": "LIT",         # Global X Lithium & Battery Tech ETF
    "URANIUM": "URA",         # Global X Uranium ETF
    
    # --- IX. Crypto ---
    "BTC_PRICE": "BTC-USD",
    "ETH_PRICE": "ETH-USD",
    "SOL_PRICE": "SOL-USD",
    "STABLE_MCAP": None,      # Requires specialized API (DefiLlama), skip for yfinance
    "DEFI_TVL": None,         # Requires specialized API, skip
    
    # --- VII. Biosphere ---
    "ENSO_INDEX": None,       # NOAA data, skip yfinance
    "DEGREE_DAYS": None,      # NOAA data, skip yfinance
    "CORN_PRICE": "ZC=F",     # Corn Futures
    "WHEAT_PRICE": "ZW=F",    # Wheat Futures
    "FERTILIZER": "MOO",      # VanEck Agribusiness ETF (Proxy)
    "PANDEMIC_SIG": "PFE",    # Proxy: Pfizer (Biobot not public free API) -> Maybe skip for simple start
    
    # --- III. Supply Chain ---
    "BALTIC_DRY": "BDI",      # Often hard to get on free YF. Try proxy or skip.
    "LME_COPPER_INV": "COPX", # Global X Copper Miners (Proxy for inventory/supply side)
    "CUSHING_OIL": "USO",     # United States Oil Fund (Proxy for WTI storage/price dynamics)
}

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def ingest_brainiac_sectors():
    client = YahooFinanceClient()
    
    # Target Sectors for this script (Phase 1)
    target_sectors = [Sector.CORP, Sector.ENERGY, Sector.CRYPTO, Sector.BIO, Sector.SUPPLY]
    
    print("🧠 Starting Brainiac V3 Sector Ingestion...")
    print(f"   Target Sectors: {[s.name for s in target_sectors]}")
    
    # Iterate through all nodes in schema
    all_nodes = BrainiacSchema.get_all_nodes()
    
    success_count = 0
    fail_count = 0
    skip_count = 0
    
    for node in all_nodes:
        # Filter for Phase 1 sectors
        if node.sector not in target_sectors:
            continue
            
        # Get Ticker
        ticker = TICKER_MAP.get(node.id)
        
        if not ticker:
            print(f"⏩ Skipping {node.id} ({node.name}) - No Ticker Mapped")
            skip_count += 1
            continue
            
        print(f"\n📥 Fetching {node.id} -> Ticker: {ticker}")
        
        # Fetch Data (2020-01-01 to Present)
        df = client.fetch_daily_prices(ticker, start_date="2020-01-01")
        
        if not df.empty:
            # Save
            # Directory: data/historical/brainiac/{SECTOR_NAME}/
            sector_slug = node.sector.name.lower().split(" ")[0] # Clean slug
            save_dir = f"data/historical/brainiac/{sector_slug}"
            ensure_dir(save_dir)
            
            filename = f"{save_dir}/{node.id}.parquet"
            df.to_parquet(filename)
            print(f"   ✅ Saved to {filename} ({len(df)} rows)")
            success_count += 1
        else:
            print(f"   ❌ Failed to fetch {ticker}")
            fail_count += 1
            
    print("\n" + "="*60)
    print("Brainiac Phase 1 Ingestion Complete")
    print(f"✅ Success: {success_count}")
    print(f"❌ Failed:  {fail_count}")
    print(f"⏩ Skipped: {skip_count}")
    print("="*60)

if __name__ == "__main__":
    ingest_brainiac_sectors()
