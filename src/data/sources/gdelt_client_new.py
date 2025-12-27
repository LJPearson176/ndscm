"""
GDELT API Client (Semantic Filtering)
=====================================
Fetches Article Volume & Avg Tone for specific boolean queries using the GDELT Doc API.
Used for: Taiwan Stability, Trade War, Cyber Conflict.

Requires: gdeltdoc
"""

import pandas as pd
from datetime import datetime, timedelta
from gdeltdoc import GdeltDoc, Filters

class GdeltSemanticClient:
    
    def __init__(self):
        self.gdelt = GdeltDoc()
        
    def fetch_semantic_signal(self, query: str, start_date: str, end_date: str = None) -> pd.DataFrame:
        """
        Fetches daily timeline of Volume/Tone for a specific semantic query.
        
        Args:
            query: Boolean search string (e.g. "Taiwan AND Conflict")
            start_date: YYYY-MM-DD
            end_date: YYYY-MM-DD
            
        Returns:
            DataFrame with [date, volume, tone]
        """
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')
            
        # GDELT Doc API expects simple constraints.
        # Queries for Timeline Volume/Tone
        
        print(f"🌍 GDELT Query: '{query}' ({start_date} to {end_date})")
        
        try:
            f = Filters(
                keyword=query,
                start_date=start_date,
                end_date=end_date
            )
            
            # 1. Fetch Volume (TimelineVol)
            ts_vol = self.gdelt.timeline_search("timelinevol", f)
            
            if ts_vol.empty:
                print(f"⚠️  No GDELT Volume data for '{query}'")
                return pd.DataFrame()
            
            # 2. Fetch Tone (TimelineTone)
            ts_tone = self.gdelt.timeline_search("timelinetone", f)
            
            # Align
            # GDELT returns 'datetime' column
            ts_vol['date'] = pd.to_datetime(ts_vol['datetime'])
            ts_vol = ts_vol.set_index('date')[['Volume Intensity']].resample('D').sum() # Vol is count
            
            if not ts_tone.empty:
                ts_tone['date'] = pd.to_datetime(ts_tone['datetime'])
                ts_tone = ts_tone.set_index('date')[['Average Tone']].resample('D').mean() # Tone is avg
                
                # Merge
                merged = pd.merge(ts_vol[['Volume Intensity']], ts_tone[['Average Tone']], left_index=True, right_index=True, how='inner')
                merged.columns = ['volume', 'tone']
            else:
                merged = pd.DataFrame(ts_vol['Volume Intensity'])
                merged.columns = ['volume']
                merged['tone'] = 0.0
                
            merged = merged.reset_index()
            return merged

        except Exception as e:
            print(f"❌ GdeltDoc Error: {e}")
            return pd.DataFrame()

if __name__ == "__main__":
    client = GdeltSemanticClient()
    df = client.fetch_semantic_signal("Taiwan AND Conflict", "2024-01-01")
    print("\nSample Data:")
    print(df.tail())
