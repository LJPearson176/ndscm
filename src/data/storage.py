"""
Data Storage Manager
Handles Parquet-based persistence for time series data.
"""

import pandas as pd
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

class DataStorage:
    """
    Manages storage of time series data using Parquet format.
    
    Directory structure:
        data/historical/{source}/{series_id}.parquet
        data/daily/{YYYY-MM-DD}/{source}_{series_id}.parquet
        data/processed/training_sets/{name}.parquet
    """
    
    def __init__(self, base_dir: str = 'data'):
        self.base_dir = Path(base_dir)
        
        # Ensure directories exist
        self.historical_dir = self.base_dir / 'historical'
        self.daily_dir = self.base_dir / 'daily'
        self.processed_dir = self.base_dir / 'processed' / 'training_sets'
        
        for dir_path in [self.historical_dir, self.daily_dir, self.processed_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def save_historical(self, 
                       df: pd.DataFrame,
                       source: str,
                       series_id: str):
        """
        Save historical time series data.
        
        Args:
            df: DataFrame with 'date' and 'value' columns
            source: Data source (e.g., 'fred', 'alpha_vantage')
            series_id: Series identifier
        """
        if df.empty:
            print(f"⚠️  Empty DataFrame for {series_id}, skipping save")
            return
        
        source_dir = self.historical_dir / source
        source_dir.mkdir(exist_ok=True)
        
        filepath = source_dir / f"{series_id}.parquet"
        
        # Ensure date column is datetime
        if 'date' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['date']):
            df = df.copy()
            df['date'] = pd.to_datetime(df['date'])
        
        df.to_parquet(filepath, index=False, engine='pyarrow')
        
        print(f"✅ Saved {len(df)} rows to {filepath}")
    
    def load_historical(self,
                       source: str,
                       series_id: str) -> pd.DataFrame:
        """
        Load historical time series data.
        
        Returns:
            DataFrame or empty DataFrame if not found
        """
        filepath = self.historical_dir / source / f"{series_id}.parquet"
        
        if not filepath.exists():
            print(f"⚠️  File not found: {filepath}")
            return pd.DataFrame()
        
        df = pd.read_parquet(filepath)
        print(f"✅ Loaded {len(df)} rows from {filepath}")
        
        return df
    
    def save_daily_snapshot(self,
                           df: pd.DataFrame,
                           source: str,
                           series_id: str,
                           snapshot_date: Optional[str] = None):
        """
        Save daily data snapshot.
        
        Args:
            df: DataFrame to save
            source: Data source
            series_id: Series ID
            snapshot_date: Date string YYYY-MM-DD (default: today)
        """
        if df.empty:
            return
        
        if not snapshot_date:
            snapshot_date = datetime.now().strftime('%Y-%m-%d')
        
        day_dir = self.daily_dir / snapshot_date
        day_dir.mkdir(exist_ok=True)
        
        filepath = day_dir / f"{source}_{series_id}.parquet"
        df.to_parquet(filepath, index=False)
        
        print(f"✅ Daily snapshot saved: {filepath}")
    
    def save_training_set(self,
                         df: pd.DataFrame,
                         name: str):
        """
        Save processed training set for NOTEARS.
        
        Args:
            df: Wide-format DataFrame (columns = series, rows = time)
            name: Training set name (e.g., 'macro_500d')
        """
        filepath = self.processed_dir / f"{name}.parquet"
        df.to_parquet(filepath, index=True)
        
        print(f"✅ Training set saved: {filepath} ({df.shape})")
    
    def load_training_set(self, name: str) -> pd.DataFrame:
        """Load training set."""
        filepath = self.processed_dir / f"{name}.parquet"
        
        if not filepath.exists():
            print(f"⚠️  Training set not found: {name}")
            return pd.DataFrame()
        
        return pd.read_parquet(filepath)
    
    def list_historical_series(self, source: str) -> list:
        """List all available series for a source."""
        source_dir = self.historical_dir / source
        
        if not source_dir.exists():
            return []
        
        files = list(source_dir.glob('*.parquet'))
        return [f.stem for f in files]


# Example usage
if __name__ == "__main__":
    storage = DataStorage()
    
    print("\n" + "="*60)
    print("Testing Data Storage")
    print("="*60)
    
    # Create test data
    test_df = pd.DataFrame({
        'date': pd.date_range('2023-01-01', periods=100),
        'value': range(100),
        'series_id': 'TEST_SERIES'
    })
    
    # Save historical
    storage.save_historical(test_df, 'test_source', 'TEST_SERIES')
    
    # Load back
    loaded = storage.load_historical('test_source', 'TEST_SERIES')
    print(f"\nLoaded shape: {loaded.shape}")
    
    # List series
    series = storage.list_historical_series('test_source')
    print(f"Available series: {series}")
    
    print("\n✅ Data storage functional!")
