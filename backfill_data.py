"""
Standalone Historical Data Backfill
Run from project root: python3 backfill_data.py
"""

import pandas as pd
from datetime import datetime
import sys
import os

# Load environment variables from .env
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("✅ Loaded .env file")
except ImportError:
    print("⚠️  python-dotenv not installed. Using system env vars only.")

# Direct imports from specific files
exec(open('src/data/sources/fred_client.py').read())
exec(open('src/data/sources/yahoo_finance_client.py').read())
exec(open('src/data/storage.py').read())

def run_backfill():
    """Execute historical data backfill."""
    print("="*70)
    print("  MAH-NDSCM Historical Data Backfill")
    print("  Period: 2020-01-01 to present")
    print("="*70)
    
    storage = DataStorage()
    start_date = '2020-01-01'
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    results = {'fred': [], 'yahoo': []}
    
    # FRED backfill
    print("\n📊 Fetching FRED Data...")
    fred = FREDClient()
    
    fred_series = ['CPIAUCSL', 'UNRATE', 'DFF', 'DGS10', 'GDP', 'PAYEMS']
    
    for i, series_id in enumerate(fred_series, 1):
        print(f"  [{i}/{len(fred_series)}] {series_id}...", end=' ')
        try:
            df = fred.fetch_series(series_id, start_date, end_date)
            if len(df) > 0:
                storage.save_historical(df, 'fred', series_id)
                results['fred'].append(series_id)
                print(f"✅ {len(df)} obs")
            else:
                print("❌")
        except Exception as e:
            print(f"❌ {e}")
    
    # Yahoo Finance backfill
    print("\n📈 Fetching Yahoo Finance Data...")
    yahoo = YahooFinanceClient()
    
    symbols = ['SPY', '^VIX', 'GLD', 'CL=F', 'EURUSD=X']
    
    for i, symbol in enumerate(symbols, 1):
        print(f"  [{i}/{len(symbols)}] {symbol}...", end=' ')
        try:
            df = yahoo.fetch_daily_prices(symbol, start_date, end_date)
            if len(df) > 0:
                safe_name = symbol.replace('^', '').replace('=', '_')
                storage.save_historical(df, 'yahoo_finance', safe_name)
                results['yahoo'].append(symbol)
                print(f"✅ {len(df)} obs")
            else:
                print("❌")
        except Exception as e:
            print(f"❌ {str(e)[:50]}")
    
    # Create merged dataset
    print("\n🔄 Creating merged training set...")
    all_dfs = []
    
    for series_id in results['fred']:
        df = storage.load_historical('fred', series_id)
        if len(df) > 0:
            df = df.set_index('date')[['value']].rename(columns={'value': series_id})
            all_dfs.append(df)
    
    for symbol in results['yahoo']:
        safe_name = symbol.replace('^', '').replace('=', '_')
        df = storage.load_historical('yahoo_finance', safe_name)
        if len(df) > 0:
            df = df.set_index('date')[['value']].rename(columns={'value': safe_name})
            all_dfs.append(df)
    
    if all_dfs:
        merged = pd.concat(all_dfs, axis=1)
        merged.index.name = 'date'
        merged = merged.resample('D').last().fillna(method='ffill')
        
        storage.save_training_set(merged, 'macro_full')
        
        print(f"\n✅ Training set created: {merged.shape}")
        print(f"   Columns: {list(merged.columns)}")
        print(f"   Date range: {merged.index.min()} to {merged.index.max()}")
        print(f"   Completeness: {100 - (merged.isnull().sum().sum() / merged.size * 100):.1f}%")
    
    print("\n" + "="*70)
    print("  BACKFILL COMPLETE")
    print(f"  FRED: {len(results['fred'])} series")
    print(f"  Yahoo: {len(results['yahoo'])} series")
    print("="*70)
    print("\n✅ Ready for NOTEARS training!")

if __name__ == "__main__":
    run_backfill()
