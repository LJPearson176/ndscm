import os
import pandas as pd
from fredapi import Fred
from gdeltdoc import GdeltDoc, Filters

# --- CONFIGURATION ---
# Get a free API key at: https://fred.stlouisfed.org/docs/api/api_key.html
FRED_API_KEY = os.getenv("FRED_API_KEY") 
START_DATE = "2023-01-01"
END_DATE = "2024-01-01"

def fetch_economic_ground_truth():
    """
    Fetches the 'System State' (The Effect)
    Target Series:
    - BDI: Baltic Dry Index (Shipping costs) - Proxy: BORY (if avail) or PPI for Transportation
    - GASREGW: US Regular Gas Price
    - CPIAUCSL: Consumer Price Index (Inflation)
    """
    print("Fetching FRED Economic Data...")
    if not FRED_API_KEY:
        print("⚠️  No FRED_API_KEY found. Skipping FRED fetch.")
        return pd.DataFrame() # Return empty DF

    fred = Fred(api_key=FRED_API_KEY)
    
    try:
        # Example: Producer Price Index by Commodity: Transportation Services
        # Note: WPU3012 is PPI for Transport
        # Core Indicators
        shipping_costs = fred.get_series('WPU3012', observation_start=START_DATE, observation_end=END_DATE)
        gas_prices = fred.get_series('GASREGW', observation_start=START_DATE, observation_end=END_DATE)
        cpi = fred.get_series('CPIAUCSL', observation_start=START_DATE, observation_end=END_DATE)
        
        # New Expanded Hub Nodes (World Model Expansion)
        fed_funds = fred.get_series('FEDFUNDS', observation_start=START_DATE, observation_end=END_DATE)
        ten_year = fred.get_series('GS10', observation_start=START_DATE, observation_end=END_DATE)
        vix = fred.get_series('VIXCLS', observation_start=START_DATE, observation_end=END_DATE)
        housing = fred.get_series('HOUST', observation_start=START_DATE, observation_end=END_DATE)
        unemployment = fred.get_series('UNRATE', observation_start=START_DATE, observation_end=END_DATE)
        
        # Tech Supply (Semiconductors PPI)
        tech_supply = fred.get_series('PCU33443344', observation_start=START_DATE, observation_end=END_DATE)
        
        # Combine into DataFrame
        df = pd.DataFrame({
            "Shipping": shipping_costs,
            "Gas": gas_prices,
            "CPI": cpi,
            "Fed_Funds": fed_funds,
            "Yield_10Y": ten_year,
            "VIX": vix,
            "Housing": housing,
            "Unemployment": unemployment,
            "Tech_Supply": tech_supply
        })
        
        # Forward fill to handle mixed frequencies (Daily/Weekly/Monthly)
        df = df.resample('D').ffill().dropna()
        print(f"✅ Extracted {len(df)} days of Expanded Economic State (9 series).")
        return df
    except Exception as e:
        print(f"❌ Error fetching FRED data: {e}")
        return pd.DataFrame()

def fetch_causal_events():
    """
    Fetches 'The Cause' (News Events) from GDELT.
    We look for 'Strike' or 'Sanction' events involving key actors using GDELT Doc API.
    Note: GDELT Doc API 2.0 returns article metadata. For structured 'Events', we might query GKG.
    But 'gdeltdoc' lib primarily searches the Article list. 
    
    For MVP, we will use keywords to find 'Tone' time series.
    """
    print("Fetching GDELT Event Data...")
    gd = GdeltDoc()

    # Search for "Port Strike" or "Sanctions"
    # We want a Timeline of volume/tone
    filters = Filters(
        keyword="strike",
        start_date=START_DATE,
        end_date=END_DATE,
        country="US"
    )
    
    try:
        # Get Timeline of volume
        # timeline_vol = gd.timeline_search("timelinevol", filters)
        # Get Timeline of Tone
        timeline_tone = gd.timeline_search("timelinetone", filters)
        
        # Get Semantic Data (Headlines)
        # Note: article_search limits result size, so we might not get full coverage for a year.
        # We will try to fetch a broad sample.
        articles = gd.article_search(filters) 
        
        if timeline_tone.empty:
            print("⚠️  No GDELT data found for filters.")
            return pd.DataFrame()

        # Process Tone (Numerical)
        # Convert 'datetime' column
        timeline_tone['datetime'] = pd.to_datetime(timeline_tone['datetime']).dt.tz_localize(None)
        timeline_tone.set_index('datetime', inplace=True)
        # Resample to Daily
        timeline_tone = timeline_tone.resample('D').mean()
        timeline_tone = timeline_tone.rename(columns={"Average Tone": "News_Tone_Strike"})

        # Process Articles (Textual)
        if not articles.empty:
            # Import Refinery
            try:
                from src.nlp.refinery import SemanticRefiner
                refiner = SemanticRefiner()
            except ImportError:
                print("⚠️ SemanticRefiner not found, using default contagion.")
                refiner = None

            # Columns: url, url_mobile, title, seendate, socialimage, domain, language, sourcecountry
            # We need to convert 'seendate' (format '20230502T163000Z') to datetime
            articles['datetime'] = pd.to_datetime(articles['seendate'])
             # Remove timezone
            articles['datetime'] = articles['datetime'].dt.tz_localize(None)
            
            # Aggregate headlines by day
            articles['date_day'] = articles['datetime'].dt.floor('D')
            
            # Combine top 5 headlines into one text blob
            grouped = articles.groupby('date_day')['title'].apply(lambda x: " | ".join(x.head(5)))
            
            # DataFrame wrapper
            daily_headlines = grouped.to_frame()
            daily_headlines.rename(columns={'title': 'News_Headline'}, inplace=True)
            
            # Apply Refinery to compute Contagion
            def get_contagion(text):
                if refiner:
                    res = refiner.process(text)
                    return res['contagion_multiplier']
                return 1.0
                
            daily_headlines['Contagion_Score'] = daily_headlines['News_Headline'].apply(get_contagion)
            
            # Merge Article Text into Tone DataFrame
            timeline_tone = timeline_tone.join(daily_headlines)
            # Fill missing
            timeline_tone['News_Headline'] = timeline_tone['News_Headline'].fillna("No major news reported.")
            timeline_tone['Contagion_Score'] = timeline_tone['Contagion_Score'].fillna(1.0)
        else:
            timeline_tone['News_Headline'] = "No major news reported."
            timeline_tone['Contagion_Score'] = 1.0
            
        print(f"✅ Extracted {len(timeline_tone)} days of GDELT Signals + Text + Contagion.")
        return timeline_tone[['News_Tone_Strike', 'News_Headline', 'Contagion_Score']]
        
    except Exception as e:
        print(f"❌ Error fetching GDELT data: {e}")
        return pd.DataFrame()

def main():
    print("🚀 Starting Macro-Causal Ingestion...")
    
    df_econ = fetch_economic_ground_truth()
    df_events = fetch_causal_events()
    
    if df_econ.empty and df_events.empty:
        print("❌ Data fetch failed completely.")
        return

    # Merge
    # Econ is Daily, Events might be irregular or higher freq?
    # GDELT gdeltdoc timeline is usually daily or 15min.
    # We assume Daily for MVP alignment.
    
    print("Merging Macro Dataset...")
    # Join on index (Date)
    merged_df = pd.concat([df_econ, df_events], axis=1).ffill().dropna()
    
    print(f"✅ Final Macro Dataset: {merged_df.shape}")
    print(merged_df.head())
    
    # Save
    os.makedirs("data/macro", exist_ok=True)
    csv_path = "data/macro/macro_history.csv"
    merged_df.to_csv(csv_path)
    print(f"💾 Saved to '{csv_path}'")
    
    # Upload to Cloud
    try:
        from src.tools.cloud import WasabiLakehouse
        lake = WasabiLakehouse()
        lake.upload_dataset(csv_path)
    except Exception as e:
        print(f"⚠️ Cloud Upload skipped: {e}")

if __name__ == "__main__":
    # Dynamic Date configuration
    from datetime import datetime
    END_DATE = datetime.now().strftime("%Y-%m-%d")
    print(f"📅 Running Ingestion up to {END_DATE}")
    main()
