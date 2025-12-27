"""
Brainiac Codeverse Ingestor
===========================
Fetches historical data for the 'Codeverse' sector (Phase 2).
Uses the GitHub API to track commit velocity as a proxy for 'Digital Innovation'.

Metrics: Weekly Commit Count (interpolated to daily).
"""

import os
import pandas as pd
from datetime import datetime, timedelta
from src.model.schema_v3_brainiac import BrainiacSchema, Sector
from src.data.sources.github_client import GithubClient


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

from src.model.brainiac_schema_full import SCHEMA

def ingest_codeverse():
    print("🧠 Starting Brainiac Phase 2: Ingesting Codeverse (GitHub)...")
    
    if "CODE" not in SCHEMA:
        print("❌ CODE sector not found in schema.")
        return

    nodes = SCHEMA["CODE"]["nodes"] # Dictionary: NODE_ID -> Repo Name
    client = GithubClient()
    
    save_dir = "data/historical/brainiac/code"
    ensure_dir(save_dir)
    
    total_commits = 0
    
    for node_id, repo_name in nodes.items():
        if "/" not in repo_name:
            print(f"⚠️  Invalid repo name for {node_id}: {repo_name}")
            continue
            
        owner, repo = repo_name.split("/")
        print(f"📥 Fetching {node_id} -> {owner}/{repo}")
        
        df = client.fetch_commit_activity(owner, repo)
        
        if not df.empty:
            # Upsample: Weekly -> Daily
            df = df.set_index('date')
            # Resample to Daily (using first() to capture value, then interpolate)
            # Commit activity is "commits per week".
            # Daily rate ~ weekly/7.
            df_daily = df.resample('D').first()
            df_daily['value'] = df_daily['value'].interpolate(method='time') / 7.0
            
            df_daily['series_id'] = node_id
            df_daily = df_daily.reset_index()
            # Drop timezone if present
            if df_daily['date'].dt.tz is not None:
                df_daily['date'] = df_daily['date'].dt.tz_localize(None)
            
            filename = f"{save_dir}/{node_id}.parquet"
            df_daily.to_parquet(filename)
            print(f"   ✅ Saved to {filename}")
            total_commits += df_daily['value'].sum()
        else:
            print(f"   ❌ No data for {node_id} ({owner}/{repo})")

    print("\n" + "="*60)
    print("Codeverse Ingestion Complete")
    print(f"Total estimated daily commits ingested: {total_commits:,.0f}")
    print("="*60)

if __name__ == "__main__":
    ingest_codeverse()
