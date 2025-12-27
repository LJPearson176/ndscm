import pandas as pd
from src.data.brainiac_builder import BrainiacDataBuilder
from src.model.schema_v3_brainiac import Sector

def debug_codeverse_alignment():
    print("🐞 Debugging Codeverse Alignment...")
    try:
        builder = BrainiacDataBuilder()
        # We manually run the steps from build_sector_dataset to inspect
        sector = Sector.CODE
        sector_slug = sector.name.lower().split(" ")[0]
        base_dir = "data/historical/brainiac"
        sector_dir = f"{base_dir}/{sector_slug}"
        import glob, os
        files = glob.glob(f"{sector_dir}/*.parquet")
        
        dfs = []
        for f in files:
            node_id = os.path.basename(f).replace('.parquet', '')
            df = pd.read_parquet(f)
            if 'date' in df.columns:
                df = df.set_index('date')
            clean_df = df[['value']].rename(columns={'value': node_id})
            print(f"File: {node_id}, Shape: {clean_df.shape}, Range: {clean_df.index.min()} to {clean_df.index.max()}")
            dfs.append(clean_df)
            
        merged = pd.concat(dfs, axis=1, join='outer')
        print(f"\nMerged (Outer) Shape: {merged.shape}")
        print("Head of Merged:\n", merged.head())
        print("Tail of Merged:\n", merged.tail())
        
        # Check NaNs
        print("\nNaN Counts:\n", merged.isna().sum())
        
        # Attempt interpolate
        filled = merged.interpolate(method='time', limit=30)
        filled = filled.fillna(method='bfill').fillna(method='ffill')
        print("\nFilled Shape:", filled.shape)
        print("Filled NaN Counts:\n", filled.isna().sum())
        
        # Attempt drop
        final = filled.dropna()
        print("\nFinal Shape (after dropna):", final.shape)
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    debug_codeverse_alignment()
