"""
Historical Data Backfill Script
Fetches 5 years of macro and market data for NOTEARS training.
"""

import pandas as pd
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.sources.fred_client import FREDClient, FRED_MACRO_SERIES
from data.sources.yahoo_finance_client import YahooFinanceClient, YAHOO_FINANCE_SYMBOLS
from data.storage import DataStorage
import time

class HistoricalBackfill:
    """
    Orchestrates historical data backfill from multiple sources.
    """
    
    def __init__(self, start_date: str = '2020-01-01'):
        self.start_date = start_date
        self.end_date = datetime.now().strftime('%Y-%m-%d')
        
        self.fred_client = FREDClient()
        self.yahoo_client = YahooFinanceClient()
        self.storage = DataStorage()
        
        self.results = {
            'fred': {'success': [], 'failed': []},
            'yahoo': {'success': [], 'failed': []}
        }
    
    def backfill_fred(self, series_ids: list = None):
        """Backfill FRED data."""
        if series_ids is None:
            series_ids = list(FRED_MACRO_SERIES.keys())
        
        print("\n" + "="*70)
        print(f"  FRED Backfill: {len(series_ids)} series")
        print(f"  Period: {self.start_date} to {self.end_date}")
        print("="*70)
        
        for i, series_id in enumerate(series_ids, 1):
            print(f"\n[{i}/{len(series_ids)}] Fetching {series_id} ({FRED_MACRO_SERIES.get(series_id, 'Unknown')})")
            
            try:
                df = self.fred_client.fetch_series(
                    series_id,
                    start_date=self.start_date,
                    end_date=self.end_date
                )
                
                if len(df) > 0:
                    self.storage.save_historical(df, 'fred', series_id)
                    self.results['fred']['success'].append(series_id)
                else:
                    print(f"  ⚠️  No data returned")
                    self.results['fred']['failed'].append(series_id)
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
                self.results['fred']['failed'].append(series_id)
    
    def backfill_yahoo(self, symbols: list = None):
        """Backfill Yahoo Finance data."""
        if symbols is None:
            # Select key symbols (not all, to save time)
            symbols = [
                'SPY', '^GSPC', '^VIX',  # Equities & volatility
                'GLD', 'GC=F',            # Gold
                'CL=F', 'USO',            # Oil
                'EURUSD=X', '^TNX'        # Forex & rates
            ]
        
        print("\n" + "="*70)
        print(f"  Yahoo Finance Backfill: {len(symbols)} symbols")
        print(f"  Period: {self.start_date} to {self.end_date}")
        print("="*70)
        
        for i, symbol in enumerate(symbols, 1):
            print(f"\n[{i}/{len(symbols)}] Fetching {symbol}")
            
            try:
                df = self.yahoo_client.fetch_daily_prices(
                    symbol,
                    start_date=self.start_date,
                    end_date=self.end_date
                )
                
                if len(df) > 0:
                    # Clean symbol name for file storage
                    safe_symbol = symbol.replace('^', '').replace('=', '_')
                    self.storage.save_historical(df, 'yahoo_finance', safe_symbol)
                    self.results['yahoo']['success'].append(symbol)
                else:
                    print(f"  ⚠️  No data returned")
                    self.results['yahoo']['failed'].append(symbol)
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
                self.results['yahoo']['failed'].append(symbol)
    
    def create_merged_dataset(self, output_name: str = 'macro_full'):
        """
        Merge all fetched data into single training DataFrame.
        
        Returns:
            Wide DataFrame with date index, columns for each series
        """
        print("\n" + "="*70)
        print("  Creating Merged Training Dataset")
        print("="*70)
        
        all_dfs = []
        
        # Load all FRED series
        for series_id in self.results['fred']['success']:
            df = self.storage.load_historical('fred', series_id)
            if len(df) > 0:
                df = df.set_index('date')[['value']].rename(columns={'value': series_id})
                all_dfs.append(df)
        
        # Load all Yahoo series
        for symbol in self.results['yahoo']['success']:
            safe_symbol = symbol.replace('^', '').replace('=', '_')
            df = self.storage.load_historical('yahoo_finance', safe_symbol)
            if len(df) > 0:
                df = df.set_index('date')[['value']].rename(columns={'value': safe_symbol})
                all_dfs.append(df)
        
        if not all_dfs:
            print("❌ No data to merge!")
            return pd.DataFrame()
        
        # Merge all
        merged = pd.concat(all_dfs, axis=1)
        merged.index.name = 'date'
        
        # Resample to daily frequency and forward-fill
        merged = merged.resample('D').last().fillna(method='ffill')
        
        # Save
        self.storage.save_training_set(merged, output_name)
        
        return merged
    
    def generate_report(self):
        """Print backfill summary report."""
        print("\n" + "="*70)
        print("  BACKFILL COMPLETE")
        print("="*70)
        
        fred_success = len(self.results['fred']['success'])
        fred_failed = len(self.results['fred']['failed'])
        yahoo_success = len(self.results['yahoo']['success'])
        yahoo_failed = len(self.results['yahoo']['failed'])
        
        print(f"\nFRED: {fred_success} success, {fred_failed} failed")
        if fred_failed > 0:
            print(f"  Failed: {', '.join(self.results['fred']['failed'])}")
        
        print(f"\nYahoo Finance: {yahoo_success} success, {yahoo_failed} failed")
        if yahoo_failed > 0:
            print(f"  Failed: {', '.join(self.results['yahoo']['failed'])}")
        
        print(f"\nTotal series: {fred_success + yahoo_success}")
        print(f"Period: {self.start_date} to {self.end_date}")
        
        # Check for merged dataset
        merged = self.storage.load_training_set('macro_full')
        if not merged.empty:
            print(f"\n✅ Training set created: {merged.shape}")
            print(f"   Columns: {list(merged.columns)}")
            print(f"   Date range: {merged.index.min()} to {merged.index.max()}")
            
            # Data quality stats
            null_pct = (merged.isnull().sum().sum() / merged.size) * 100
            print(f"   Completeness: {100-null_pct:.1f}%")


def main():
    """Run historical backfill."""
    print("="*70)
    print("  MAH-NDSCM Historical Data Backfill")
    print("  Target: 5 years (2020-2025)")
    print("="*70)
    
    backfill = HistoricalBackfill(start_date='2020-01-01')
    
    # Step 1: FRED data
    backfill.backfill_fred()
    
    # Step 2: Yahoo Finance data
    backfill.backfill_yahoo()
    
    # Step 3: Merge into training set
    merged = backfill.create_merged_dataset('macro_full')
    
    # Step 4: Report
    backfill.generate_report()
    
    print("\n✅ Backfill complete! Ready for NOTEARS training.")
    print(f"📁 Data location: data/processed/training_sets/macro_full.parquet")


if __name__ == "__main__":
    main()
