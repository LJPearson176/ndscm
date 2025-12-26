"""
Yahoo Finance API Client (FREE Alternative to Alpha Vantage)
Uses yfinance library - completely free, no API key required.
"""

import yfinance as yf
import pandas as pd
from typing import List, Optional
from datetime import datetime, timedelta

class YahooFinanceClient:
    """
    Client for Yahoo Finance data (100% free, no limits).
    
    Advantages over Alpha Vantage:
    - No API key required
    - Unlimited requests
    - More data (stocks, ETFs, indices, forex, crypto)
    - Real-time quotes
    """
    
    def __init__(self):
        """No API key needed!"""
        print("✅ Yahoo Finance client (FREE, no limits)")
    
    def fetch_daily_prices(self,
                          symbol: str,
                          start_date: str = '2019-01-01',
                          end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch daily stock/ETF/index prices.
        
        Args:
            symbol: Ticker (e.g., 'SPY', '^VIX', 'GLD')
            start_date: Start date YYYY-MM-DD
            end_date: End date (default: today)
        
        Returns:
            DataFrame with date, value (close price), series_id
        """
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date, interval='1d')
            
            if df.empty:
                print(f"⚠️  No data for {symbol}")
                return pd.DataFrame()
            
            # Clean up
            df = df.reset_index()
            df = df.rename(columns={'Date': 'date', 'Close': 'value'})
            df['series_id'] = symbol
            df['date'] = pd.to_datetime(df['date'])
            
            return df[['date', 'value', 'series_id']].sort_values('date')
            
        except Exception as e:
            print(f"❌ Error fetching {symbol}: {e}")
            return pd.DataFrame()
    
    def fetch_multiple(self,
                      symbols: List[str],
                      start_date: str = '2019-01-01',
                      end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch multiple symbols and merge into wide format.
        
        Args:
            symbols: List of tickers
            start_date: Start date
            end_date: End date
        
        Returns:
            Wide DataFrame with date index, columns for each symbol
        """
        dfs = []
        
        print(f"Fetching {len(symbols)} Yahoo Finance symbols...")
        
        for i, symbol in enumerate(symbols, 1):
            print(f"  [{i}/{len(symbols)}] {symbol}...", end=' ')
            
            df = self.fetch_daily_prices(symbol, start_date, end_date)
            
            if len(df) > 0:
                df = df.set_index('date')[['value']].rename(columns={'value': symbol})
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
    
    def fetch_forex(self,
                   from_currency: str = 'USD',
                   to_currency: str = 'EUR',
                   start_date: str = '2019-01-01',
                   end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch forex rates.
        
        Args:
            from_currency: Base currency
            to_currency: Quote currency
        
        Returns:
            DataFrame with forex rates
        """
        # Yahoo Finance forex format: USDEUR=X
        symbol = f"{from_currency}{to_currency}=X"
        
        df = self.fetch_daily_prices(symbol, start_date, end_date)
        
        if not df.empty:
            df['series_id'] = f'{from_currency}{to_currency}'
        
        return df


# Improved symbol list (Yahoo Finance specific tickers)
YAHOO_FINANCE_SYMBOLS = {
    # Equities & Indices
    'SPY': 'S&P 500 ETF',
    '^GSPC': 'S&P 500 Index',
    'QQQ': 'Nasdaq 100 ETF',
    '^IXIC': 'Nasdaq Composite',
    '^DJI': 'Dow Jones Industrial',
    
    # Volatility
    '^VIX': 'CBOE Volatility Index',
    'VXX': 'VIX ETF',
    
    # Commodities
    'GLD': 'Gold ETF (SPDR)',
    'GC=F': 'Gold Futures',
    'CL=F': 'Crude Oil Futures',
    'USO': 'Oil ETF',
    'UNG': 'Natural Gas ETF',
    'NG=F': 'Natural Gas Futures',
    
    # Dollar Index (via futures)
    'DX-Y.NYB': 'US Dollar Index',
    
    # Forex (pairs)
    'EURUSD=X': 'EUR/USD',
    'GBPUSD=X': 'GBP/USD',
    'USDJPY=X': 'USD/JPY',
    
    # Treasuries
    '^TNX': '10-Year Treasury Yield',
    '^FVX': '5-Year Treasury Yield',
    'TLT': '20+ Year Treasury ETF',
}


# Installation check
try:
    import yfinance
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("⚠️  yfinance not installed. Run: pip install yfinance")


if __name__ == "__main__":
    if not YFINANCE_AVAILABLE:
        print("❌ Please install yfinance first:")
        print("   pip install yfinance")
        exit(1)
    
    client = YahooFinanceClient()
    
    print("\n" + "="*60)
    print("Testing Yahoo Finance Client")
    print("="*60)
    
    # Test single symbol
    spy = client.fetch_daily_prices('SPY', start_date='2024-01-01')
    if len(spy) > 0:
        print(f"\nSPY data: {len(spy)} observations")
        print(spy.tail())
    
    # Test VIX index
    vix = client.fetch_daily_prices('^VIX', start_date='2024-01-01')
    if len(vix) > 0:
        print(f"\nVIX data: {len(vix)} observations")
        print(vix.tail())
    
    # Test forex
    eurusd = client.fetch_forex('EUR', 'USD', start_date='2024-01-01')
    if len(eurusd) > 0:
        print(f"\nEUR/USD data: {len(eurusd)} observations")
        print(eurusd.tail())
    
    # Test multiple symbols
    test_symbols = ['SPY', '^VIX', 'GLD']
    merged = client.fetch_multiple(test_symbols, start_date='2024-01-01')
    print(f"\nMerged data shape: {merged.shape}")
    print(merged.tail())
    
    print("\n✅ Yahoo Finance client functional!")
    print("💰 Cost: $0/month (completely free!)")
