"""
GitHub API Client
=================
Fetches repository metrics for the 'Codeverse' sector of MAH-NDSCM.
Metrics: Stars, Commits, PRs, Forks.

Note: GitHub API only provides current stars/forks easily.
For history, we need to use the specialized 'Star History' (via stargazers endpoint)
or Commit Activity (stats/commit_activity).
"""

import requests
import pandas as pd
import os
from datetime import datetime, timedelta
from typing import Optional, List, Dict
from dotenv import load_dotenv

load_dotenv()

class GithubClient:
    
    BASE_URL = "https://api.github.com"
    
    def __init__(self):
        self.token = os.getenv("GITHUB_TOKEN")
        if not self.token:
            print("⚠️  GITHUB_TOKEN not found in .env. Rate limits will be strict (60/hr).")
            self.headers = {}
        else:
            print(f"✅ GitHub Client Authenticated")
            self.headers = {
                "Authorization": f"token {self.token}",
                "Accept": "application/vnd.github.v3+json"
            }

    def fetch_repo_stats(self, owner: str, repo: str) -> Dict:
        """Fetches high-level stats (Stars, Forks, Open Issues)."""
        url = f"{self.BASE_URL}/repos/{owner}/{repo}"
        resp = requests.get(url, headers=self.headers)
        
        if resp.status_code == 200:
            return resp.json()
        else:
            print(f"❌ Error fetching {owner}/{repo}: {resp.status_code}")
            return {}

    def fetch_commit_activity(self, owner: str, repo: str) -> pd.DataFrame:
        """
        Fetches weekly commit activity for the last year.
        Endpoint: /repos/{owner}/{repo}/stats/commit_activity
        
        Returns:
            DataFrame with [date, commits] (Weekly resolution)
        """
        url = f"{self.BASE_URL}/repos/{owner}/{repo}/stats/commit_activity"
        resp = requests.get(url, headers=self.headers)
        
        if resp.status_code == 200:
            data = resp.json()
            # Data format: List of objects {total: int, week: unix_timestamp, days: []}
            
            records = []
            for week in data:
                ts = week['week']
                dt = datetime.fromtimestamp(ts)
                count = week['total']
                records.append({"date": dt, "value": float(count)})
                
            df = pd.DataFrame(records)
            if not df.empty:
                df['series_id'] = f"COMMIT_{repo.upper()}"
            return df
        elif resp.status_code == 202:
            print(f"⏳ GitHub is computing stats for {owner}/{repo}. Try again in 10s.")
            return pd.DataFrame()
        else:
            print(f"❌ Error fetching commits for {owner}/{repo}: {resp.status_code}")
            return pd.DataFrame()

    def fetch_star_history(self, owner: str, repo: str) -> pd.DataFrame:
        """
        Fetches star history via stargazers endpoint.
        Warning: This is expensive pagination. For MVP, we might stick to commit velocity
        or use a simpler proxy (like 'watchers').
        """
        # Validating feasibility: 
        # Large repos (PyTorch) have 80k stars. Paginating 80k items takes 800 requests.
        # This will hit rate limits quickly.
        # Strategy: Use 'Participation' stats (weekly commit counts) as the primary 'Code Velocity' metric.
        pass

# Test
if __name__ == "__main__":
    client = GithubClient()
    df = client.fetch_commit_activity("pytorch", "pytorch")
    print(df.tail())
