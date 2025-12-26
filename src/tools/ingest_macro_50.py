import os
import pandas as pd
from fredapi import Fred
from gdeltdoc import GdeltDoc, Filters

# 50-Node Schema Mapping
# Ordered specifically to match user's Cluster/Index definition
SERIES_MAP = [
    ('News_Tone', 'GDELT_PLACEHOLDER'),     # 0 Trigger
    ('CPI_Inflation', 'CPIAUCSL'),          # 1 Prices
    ('PCE_Core', 'PCEPILFE'),               # 2
    ('Wages', 'CES0500000003'),             # 3
    ('Import_Px', 'IR'),                    # 4
    ('PPI_Final', 'PPIFIS'),                # 5
    ('Oil_WTI', 'DCOILWTICO'),              # 6 Energy
    ('Gas_Price', 'GASREGW'),               # 7
    ('Nat_Gas', 'DHHNGSP'),                 # 8
    ('Shipping', 'WPU3012'),                # 9 Supply
    ('Tech_PPI', 'PCU33443344'),            # 10
    ('Auto_Prod', 'DAUPSA'),                # 11
    ('Copper', 'PCOPPUSDM'),                # 12
    ('Fed_Funds', 'FEDFUNDS'),              # 13 Finance
    ('Yield_10Y', 'GS10'),                  # 14
    ('Yield_2Y', 'GS2'),                    # 15
    ('M2_Supply', 'M2SL'),                  # 16
    ('Fed_Assets', 'WALCL'),                # 17
    ('Spreads', 'BAMLC0A0CM'),              # 18
    ('DXY_Dollar', 'DTWEXBGS'),             # 19
    ('Unemployment', 'UNRATE'),             # 20 Real Econ
    ('Housing_Starts', 'HOUST'),            # 21
    ('Home_Prices', 'CSUSHPINSA'),          # 22
    ('Retail_Sales', 'RSAFS'),              # 23
    ('Ind_Prod', 'INDPRO'),                 # 24
    ('VIX', 'VIXCLS'),                      # 25 Sentiment
    ('Consumer_Sent', 'UMCSENT'),           # 26
    ('Global_FX_Yuan', 'DEXCHUS'),          # 27 FX
    ('EUR_Euro', 'DEXUSEU'),                # 28
    ('JPY_Yen', 'DEXJPUS'),                 # 29
    ('Gold', 'GOLDPMGBD228NLBM'),           # 30 Hard Asset
    ('Food_Price', 'WPU01'),                # 31
    ('Breakeven_10Y', 'T10YIE'),            # 32 Expectation
    ('Job_Openings', 'JTSJOL'),             # 33 Labor Demand
    ('Rev_Repo', 'RRPONTSYD'),              # 34 Plumbing
    ('Prime_Rate', 'DPRIME'),               # 35
    ('Save_Rate', 'PSAVERT'),               # 36
    ('Cap_Util', 'TCU'),                    # 37
    ('Bitcoin', 'CBBTCUSD'),                # 38 Risk
    ('Fin_Stress', 'STLFSI3'),              # 39 Credit
    ('Biz_Loans', 'BUSLOANS'),              # 40
    ('Mortgage_30Y', 'MORTGAGE30US'),       # 41
    ('Initial_Claims', 'ICSA'),             # 42 Labor Deep
    ('Labor_Part', 'CIVPART'),              # 43
    ('Temp_Jobs', 'TEMPHELPS'),             # 44
    ('Exports', 'EXPGS'),                   # 45 Trade
    ('Imports', 'IMPGS'),                   # 46
    ('Future_Permits', 'PERMIT'),           # 47 Housing Future
    ('Inventories', 'RETAILIRSA'),          # 48
    ('Vehicle_Sales', 'TOTALSA'),           # 49
    ('Durable_Goods', 'DGORDER'),           # 50 (Bonus?)
]

START_DATE = "2020-01-01"
END_DATE = "2024-01-01"

def fetch_gdelt_tone():
    """Fetches News Tone from GDELT."""
    print("   Fetching GDELT Tone...")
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
        print(f"   ❌ GDELT Error: {e}")
        return pd.Series(name='News_Tone')

def fetch_50_node_data():
    api_key = os.environ.get('FRED_API_KEY')
    if not api_key:
        print("❌ FRED_API_KEY not found.")
        return

    fred = Fred(api_key=api_key)
    
    print("🚀 Fetching 50-Node Macro Schema...")
    
    data_frames = {} # Map name -> Series
    
    # 1. Fetch Loop
    for name, sid in SERIES_MAP:
        if sid == 'GDELT_PLACEHOLDER':
            s = fetch_gdelt_tone()
        else:
            print(f"   Fetching {name} ({sid})...")
            try:
                s = fred.get_series(sid, observation_start=START_DATE, observation_end=END_DATE)
                s.name = name
            except Exception as e:
                print(f"   ❌ Error fetching {name}: {e}")
                s = pd.Series(name=name) # Empty
        
        data_frames[name] = s

    # 2. Assemble in Order, Filtering Empty
    ordered_list = []
    names = []
    for name, _ in SERIES_MAP:
        if name in data_frames:
            s = data_frames[name]
            if not s.empty:
                # Ensure DatetimeIndex just in case
                if not isinstance(s.index, pd.DatetimeIndex):
                     s.index = pd.to_datetime(s.index)
                ordered_list.append(s)
                names.append(name)
            else:
                print(f"   ⚠️ Skipping empty series: {name}")

    if not ordered_list:
        print("❌ All series empty.")
        return

    # 3. Merge and Align
    print("Alignment & Resampling (Forward Fill + Backfill)...")
    df = pd.concat(ordered_list, axis=1)
    
    # Ensure columns match what we preserved
    df.columns = names
    
    # Resample to Daily
    df = df.resample('D').ffill().bfill()
    
    # Drop rows if STILL NaNs (rare after bfill)
    nrows_before = len(df)
    df = df.dropna()
    print(f"Dropped {nrows_before - len(df)} rows due to persisting NaNs.")
    
    # Sanity Check
    print(f"DATA REPORT: Shape {df.shape}")
    
    # Save
    os.makedirs("data/macro", exist_ok=True)
    df.to_csv("data/macro/macro_history_50.csv")
    print("💾 Saved to 'data/macro/macro_history_50.csv'")

if __name__ == "__main__":
    fetch_50_node_data()
