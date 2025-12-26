import os
import pandas as pd
from fredapi import Fred
from gdeltdoc import GdeltDoc, Filters

# 25-Node Schema Mapping
SERIES_MAP = {
    # Cluster 0: Triggers
    'News_Tone': 'GDELT_PLACEHOLDER', 
    
    # Cluster 1: Prices
    'CPI': 'CPIAUCSL', 
    'PCE_Core': 'PCEPILFE', 
    'Wages': 'CES0500000003', 
    'Import_Px': 'IR',
    
    # Cluster 2: Energy
    'Oil_WTI': 'DCOILWTICO', 
    'Gas_Price': 'GASREGW', 
    'Nat_Gas': 'DHHNGSP',
    
    # Cluster 3: Supply
    'Shipping': 'WPU3012', 
    'Tech_PPI': 'PCU33443344', 
    'Auto_Prod': 'DAUPSA', 
    'Copper': 'PCOPPUSDM', # Global price of Copper
    
    # Cluster 4: Finance
    'Fed_Funds': 'FEDFUNDS', 
    'Yield_10Y': 'GS10', 
    'Yield_2Y': 'GS2', 
    'M2': 'M2SL', 
    'Fed_Assets': 'WALCL', 
    'Credit_Spread': 'BAMLC0A0CM', # ICE BofA US High Yield Index Option-Adjusted Spread
    'DXY_Dollar': 'DTWEXBGS', # Trade Weighted U.S. Dollar Index: Broad, Goods and Services
    
    # Cluster 5: Real Econ
    'Unemployment': 'UNRATE', 
    'Housing_Starts': 'HOUST', 
    'Home_Prices': 'CSUSHPINSA', # S&P/Case-Shiller U.S. National Home Price Index
    'Retail_Sales': 'RSAFS',
    
    # Cluster 6: Sentiment
    'VIX': 'VIXCLS', 
    'Consumer_Sent': 'UMCSENT'
}

START_DATE = "2020-01-01"
END_DATE = "2024-01-01"

def fetch_gdelt_tone():
    """Fetches News Tone from GDELT."""
    print("Fetching GDELT Tone...")
    gd = GdeltDoc()
    filters = Filters(
        keyword="economy",
        start_date=START_DATE,
        end_date=END_DATE,
        country="US"
    )
    try:
        timeline = gd.timeline_search("timelinetone", filters)
        if timeline.empty:
            return pd.Series(name='News_Tone')
            
        timeline['datetime'] = pd.to_datetime(timeline['datetime']).dt.tz_localize(None)
        timeline.set_index('datetime', inplace=True)
        # Daily Average
        daily_tone = timeline.resample('D').mean()['Average Tone']
        daily_tone.name = 'News_Tone'
        return daily_tone
    except Exception as e:
        print(f"GDELT Error: {e}")
        return pd.Series(name='News_Tone')

def fetch_25_node_data():
    api_key = os.environ.get('FRED_API_KEY')
    if not api_key:
        print("❌ FRED_API_KEY not found.")
        return

    fred = Fred(api_key=api_key)
    df_list = []
    
    print("🚀 Fetching 25-Node Macro Schema...")
    
    # 1. Fetch FRED Series
    for name, sid in SERIES_MAP.items():
        if sid == 'GDELT_PLACEHOLDER':
            continue
            
        print(f"   Fetching {name} ({sid})...")
        try:
            s = fred.get_series(sid, observation_start=START_DATE, observation_end=END_DATE)
            s.name = name
            df_list.append(s)
        except Exception as e:
            print(f"   ❌ Error fetching {name}: {e}")
            # Fallback: Create empty series? Or skip?
            # Better to skip and handle missing cols downstream or fail
            
    # 2. Fetch GDELT
    news_tone = fetch_gdelt_tone()
    if not news_tone.empty:
        df_list.append(news_tone)
    
    # Debug Series Info
    for s in df_list:
        print(f"   Series: {s.name}, Len: {len(s)}, Range: {s.index.min()} to {s.index.max()}")

    # 3. Merge and Align
    print("Alignment & Resampling (Forward Fill)...")
    df = pd.concat(df_list, axis=1)
    
    # Resample to Daily and Forward Fill (Propagate monthly values forward)
    # Also Backfill for missing starts
    df = df.resample('D').ffill().bfill()
    
    # Check dropna
    nrows_before = len(df)
    df = df.dropna()
    print(f"Dropped {nrows_before - len(df)} rows due to NaNs.")
    
    # Sanity Check
    print(f"DATA REPORT: Shape {df.shape}")
    print(f"Missing Columns: {set(SERIES_MAP.keys()) - set(df.columns)}")
    
    # Save
    os.makedirs("data/macro", exist_ok=True)
    df.to_csv("data/macro/macro_history_25.csv")
    print("💾 Saved to 'data/macro/macro_history_25.csv'")

if __name__ == "__main__":
    fetch_25_node_data()
