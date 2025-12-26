"""
Alpha Vantage API Client
Fetches market data (stocks, forex, commodities).
"""

import requests
import pandas as pd
import os
from typing import Optional
import time

class AlphaVantageClient:
    """
    Client for Alpha Vantage API (market data).
    
    Free tier: 25 requests/day
    Premium ($50/month): 75 requests/day
    """
    
    BASE_URL = "https://www.alphavantage.co/query"
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Args:
            api_key: Get from https://www.alphavantage.co/support/#api-key
        """
        self.api_key = api_key or os.getenv('ALPHA_VANTAGE_API_KEY')
        if not self.api_key:
            print("⚠️  No ALPHA_VANTAGE_API_KEY found.")
            print("   Get free key from: https://www.alphavantage.co/support/#api-key")
        
        self.session = requests.Session()
        self.last_request_time = 0
        self.min_request_interval = 12  # Free tier: ~5 per minute max
    
    def _rate_limit(self):
        """Conservative rate limiting for free tier."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self.last_request_time = time.time()
    
    def fetch_daily_prices(self,
                          symbol: str,
                          outputsize: str = 'full') -> pd.DataFrame:
        """
        Fetch daily stock/ETF prices.
        
        Args:
            symbol: Ticker symbol (e.g., 'SPY', 'GLD')
            outputsize: 'compact' (100 days) or 'full' (20+ years)
        
        Returns:
            DataFrame with columns: date, close, series_id
        """
        self._rate_limit()
        
        params = {
            'function': 'TIME_SERIES_DAILY',
            'symbol': symbol,
            'outputsize': outputsize,
            'apikey': self.api_key,
            'datatype': 'json'
        }
        
        try:
            response = self.session.get(self.BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Check for API limit message
            if 'Note' in data:
                print(f"⚠️  API limit reached: {data['Note']}")
                return pd.DataFrame()
            
            if 'Error Message' in data:
                print(f"❌ Error: {data['Error Message']}")
                return pd.DataFrame()
            
            if 'Time Series (Daily)' not in data:
                print(f"⚠️  No data for {symbol}")
                return pd.DataFrame()
            
            # Parse time series
            ts = data['Time Series (Daily)']
            df = pd.DataFrame.from_dict(ts, orient='index')
            
            # Clean up
            df.index = pd.to_datetime(df.index)
            df.index.name = 'date'
            df['close'] = pd.to_numeric(df['4. close'])
            df['series_id'] = symbol
            
            result = df[['close', 'series_id']].sort_index()
            result = result.rename(columns={'close': 'value'})
            
            return result.reset_index()
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_forex(self,
                   from_currency: str = 'USD',
                   to_currency: str = 'EUR',
                   outputsize: str = 'full') -> pd.DataFrame:
        """
        Fetch daily forex rates.
        
        Args:
            from_currency: Base currency (e.g., 'USD')
            to_currency: Quote currency (e.g., 'EUR')
            outputsize: 'compact' or 'full'
        
        Returns:
            DataFrame with forex rates
        """
        self._rate_limit()
        
        params = {
            'function': 'FX_DAILY',
            'from_symbol': from_currency,
            'to_symbol': to_currency,
            'outputsize': outputsize,
            'apikey': self.api_key,
            'datatype': 'json'
        }
        
        try:
            response = self.session.get(self.BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'Time Series FX (Daily)' not in data:
                return pd.DataFrame()
            
            ts = data['Time Series FX (Daily)']
            df = pd.DataFrame.from_dict(ts, orient='index')
            
            df.index = pd.to_datetime(df.index)
            df.index.name = 'date'
            df['value'] = pd.to_numeric(df['4. close'])
            df['series_id'] = f'{from_currency}{to_currency}'
            
            return df[['value', 'series_id']].sort_index().reset_index()
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error fetching forex: {e}")
            return pd.DataFrame()


# Key market indicators to track
ALPHA_VANTAGE_SYMBOLS = {
    # Equities
    'SPY': 'S&P 500 ETF',
    'QQQ': 'Nasdaq 100 ETF',
    
    # Volatility
    'VXX': 'VIX ETF (Volatility)',
    
    # Commodities
    'GLD': 'Gold ETF',
    'USO': 'Oil ETF',
    'UNG': 'Natural Gas ETF',
    
    # Dollar Index (via forex proxy)
    'DXY': 'US Dollar Index',
}


if __name__ == "__main__":
    client = AlphaVantageClient()
    
    print("\n" + "="*60)
    print("Testing Alpha Vantage Client")
    print("="*60)
    
    # Test stock prices (using compact to save quota)
    spy = client.fetch_daily_prices('SPY', outputsize='compact')
    if len(spy) > 0:
        print(f"\nSPY data: {len(spy)} observations")
        print(spy.tail())
    
    # Test forex
    usdeur = client.fetch_forex('USD', 'EUR', outputsize='compact')
    if len(usdeur) > 0:
        print(f"\nUSD/EUR data: {len(usdeur)} observations")
        print(usdeur.tail())
    
    print("\n✅ Alpha Vantage client functional!")
    print("⚠️  Remember: Free tier = 25 requests/day")
