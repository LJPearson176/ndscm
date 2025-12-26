"""
FRED (Federal Reserve Economic Data) API Client
Fetches macro economic time series data.
"""

import requests
import pandas as pd
import os
from typing import List, Optional
from datetime import datetime, timedelta
import time

class FREDClient:
    """
    Client for FRED (Federal Reserve Economic Data) API.
    
    Free tier: 120 requests/minute
    No API key required for basic access, but recommended for higher limits.
    """
    
    BASE_URL = "https://api.stlouisfed.org/fred"
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Args:
            api_key: FRED API key (get from https://fred.stlouisfed.org/docs/api/api_key.html)
        """
        self.api_key = api_key or os.getenv('FRED_API_KEY')
        if not self.api_key:
            print("⚠️  No FRED_API_KEY found. Using public access (limited).")
            print("   Get key from: https://fred.stlouisfed.org/docs/api/api_key.html")
        
        self.session = requests.Session()
        self.last_request_time = 0
        self.min_request_interval = 0.5  # 2 requests/second = safe rate limiting
    
    def _rate_limit(self):
        """Ensure we don't exceed rate limits."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self.last_request_time = time.time()
    
    def fetch_series(self, 
                     series_id: str,
                     start_date: str = '2019-01-01',
                     end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch a single FRED time series.
        
        Args:
            series_id: FRED series ID (e.g., 'CPIAUCSL' for CPI)
            start_date: Start date YYYY-MM-DD
            end_date: End date YYYY-MM-DD (default: today)
        
        Returns:
            DataFrame with columns: date, value, series_id
        """
        self._rate_limit()
        
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        params = {
            'series_id': series_id,
            'observation_start': start_date,
            'observation_end': end_date,
            'file_type': 'json',
            'sort_order': 'asc'
        }
        
        if self.api_key:
            params['api_key'] = self.api_key
        
        url = f"{self.BASE_URL}/series/observations"
        
        try:
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if 'observations' not in data:
                print(f"⚠️  No observations for {series_id}")
                return pd.DataFrame()
            
            # Parse observations
            observations = data['observations']
            df = pd.DataFrame(observations)
            
            # Clean up
            df['date'] = pd.to_datetime(df['date'])
            df['value'] = pd.to_numeric(df['value'], errors='coerce')
            df['series_id'] = series_id
            
            # Filter out '.' values (missing data markers)
            df = df[df['value'].notna()]
            
            return df[['date', 'value', 'series_id']].sort_values('date')
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching {series_id}: {e}")
            return pd.DataFrame()
    
    def fetch_multiple(self, 
                      series_ids: List[str],
                      start_date: str = '2019-01-01',
                      end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch multiple FRED series and merge into wide format.
        
        Args:
            series_ids: List of FRED series IDs
            start_date: Start date
            end_date: End date
        
        Returns:
            DataFrame with date index and columns for each series
        """
        dfs = []
        
        print(f"Fetching {len(series_ids)} FRED series...")
        
        for i, series_id in enumerate(series_ids, 1):
            print(f"  [{i}/{len(series_ids)}] {series_id}...", end=' ')
            
            df = self.fetch_series(series_id, start_date, end_date)
            
            if len(df) > 0:
                df = df.set_index('date')[['value']].rename(columns={'value': series_id})
                dfs.append(df)
                print(f"✅ {len(df)} obs")
            else:
                print("❌ failed")
        
        if not dfs:
            return pd.DataFrame()
        
        # Merge all series
        merged = pd.concat(dfs, axis=1)
        merged.index.name = 'date'
        
        return merged


# Curated list of key macro indicators
FRED_MACRO_SERIES = {
    # Inflation
    'CPIAUCSL': 'CPI (All Urban Consumers)',
    'CPILFESL': 'Core CPI (ex Food & Energy)',
    'PCEPI': 'PCE Price Index',
    
    # Employment
    'UNRATE': 'Unemployment Rate',
    'PAYEMS': 'Nonfarm Payrolls',
    'ICSA': 'Initial Jobless Claims',
    
    # Interest Rates & Monetary
    'DFF': 'Fed Funds Rate',
    'DGS10': '10-Year Treasury Yield',
    'DGS2': '2-Year Treasury Yield',
    'T10Y2Y': '10Y-2Y Spread',
    
    # Growth
    'GDP': 'Gross Domestic Product',
    'INDPRO': 'Industrial Production',
    'RSXFS': 'Retail Sales',
    
    # Trade & External
    'BOPGSTB': 'Trade Balance',
    'DEXUSEU': 'USD/EUR Exchange Rate',
    
    # Sentiment
    'UMCSENT': 'Consumer Sentiment Index',
}


# Example usage and testing
if __name__ == "__main__":
    client = FREDClient()
    
    # Test single series
    print("\n" + "="*60)
    print("Testing FRED Client")
    print("="*60)
    
    cpi = client.fetch_series('CPIAUCSL', start_date='2023-01-01')
    print(f"\nCPI data: {len(cpi)} observations")
    print(cpi.tail())
    
    # Test multiple series
    test_series = ['CPIAUCSL', 'UNRATE', 'DFF']
    merged = client.fetch_multiple(test_series, start_date='2023-01-01')
    print(f"\nMerged data shape: {merged.shape}")
    print(merged.tail())
    
    print("\n✅ FRED client functional!")
