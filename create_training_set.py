"""
Create complete merged training dataset from all sources.
"""
import pandas as pd
from pathlib import Path

def create_complete_dataset():
    """Merge all FRED and Yahoo Finance data."""
    
    all_dfs = []
    
    # Load FRED data
    fred_dir = Path('data/historical/fred')
    fred_series = {
        'CPIAUCSL': 'CPI',
        'UNRATE': 'Unemployment', 
        'DFF': 'FedFunds',
        'DGS10': 'Treasury10Y',
        'GDP': 'GDP',
        'PAYEMS': 'Payrolls'
    }
    
    print("Loading FRED data...")
    for file in fred_dir.glob('*.parquet'):
        series_id = file.stem
        df = pd.read_parquet(file)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')[['value']]
        
        # Use friendly name if available
        col_name = fred_series.get(series_id, series_id)
        df = df.rename(columns={'value': col_name})
        all_dfs.append(df)
        print(f"  ✅ {col_name}: {len(df)} obs")
    
    # Load Yahoo Finance data
    yahoo_dir = Path('data/historical/yahoo_finance')
    yahoo_mapping = {
        'SPY': 'SPY',
        'VIX': 'VIX',
        'GLD': 'Gold',
        'CL_F': 'Oil',
        'EURUSD_X': 'EURUSD'
    }
    
    print("\nLoading Yahoo Finance data...")
    for file in yahoo_dir.glob('*.parquet'):
        series_id = file.stem
        df = pd.read_parquet(file)
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')[['value']]
        
        # Use friendly name
        col_name = yahoo_mapping.get(series_id, series_id)
        df = df.rename(columns={'value': col_name})
        all_dfs.append(df)
        print(f"  ✅ {col_name}: {len(df)} obs")
    
    # Merge all
    print("\nMerging datasets...")
    merged = pd.concat(all_dfs, axis=1)
    merged.index.name = 'date'
    
    # Resample to daily and forward-fill
    merged = merged.resample('D').last().fillna(method='ffill')
    
    # Save
    output_path = Path('data/processed/training_sets/macro_full.parquet')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path)
    
    print(f"\n✅ Complete dataset: {merged.shape}")
    print(f"   Columns: {list(merged.columns)}")
    print(f"   Date range: {merged.index.min()} to {merged.index.max()}")
    
    # Data quality
    null_pct = (merged.isnull().sum().sum() / merged.size) * 100
    print(f"   Completeness: {100-null_pct:.1f}%")
    
    print(f"\n📁 Saved: {output_path}")
    
    return merged

if __name__ == "__main__":
    print("="*60)
    print("  Creating Complete MAH-NDSCM Training Dataset")
    print("="*60)
    df = create_complete_dataset()
    print("\n" + df.tail().to_string())
    print("\n✅ Ready for NOTEARS causal discovery!")
