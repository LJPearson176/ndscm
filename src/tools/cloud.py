import os
import boto3
import pandas as pd
from botocore.exceptions import NoCredentialsError

class WasabiLakehouse:
    def __init__(self, bucket_name="ndscm-nuplan-1tb"):
        self.bucket_name = bucket_name
        self.s3 = boto3.client(
            's3',
            endpoint_url='https://s3.us-east-1.wasabisys.com',
            aws_access_key_id=os.getenv('WASABI_ACCESS_KEY'),
            aws_secret_access_key=os.getenv('WASABI_SECRET_KEY')
        )

    def upload_dataset(self, local_path="data/macro/macro_history_50.csv"):
        """Pushes the latest ingestion to the Feature Store"""
        s3_path = "production/current_state.csv"
        print(f"☁️ Uploading {local_path} to s3://{self.bucket_name}/{s3_path}...")
        try:
            self.s3.upload_file(local_path, self.bucket_name, s3_path)
            # Also save versioned copy
            version_path = f"raw/history_{pd.Timestamp.now().strftime('%Y%m%d')}.csv"
            self.s3.upload_file(local_path, self.bucket_name, version_path)
            print("✅ Upload Success.")
        except FileNotFoundError:
            print("❌ File not found.")
        except NoCredentialsError:
            print("❌ No Credentials found.")
        except Exception as e:
            print(f"❌ Upload Failed: {e}")

    def save_model(self, model, path="model_semantic.pth", is_production=False):
        """Pushes trained weights to Model Registry"""
        import torch
        # Save locally first
        torch.save(model.state_dict(), path)
        
        # Upload
        run_id = pd.Timestamp.now().strftime('%Y%m%d_%H%M')
        s3_key = f"experiments/run_{run_id}/weights.pth"
        print(f"☁️ Uploading Checkpoint to {s3_key}...")
        try:
            self.s3.upload_file(path, self.bucket_name, s3_key)
            print(f"💾 Checkpoint saved: {s3_key}")
            
            if is_production:
                self.s3.upload_file(path, self.bucket_name, "production/active_model.pth")
                print("🚀 PROMOTED to Production (active_model.pth)")
        except Exception as e:
            print(f"⚠️ Cloud Upload Failed: {e}")

    def load_production_context(self):
        """Pulls latest Data and Model for the Dashboard"""
        print("☁️ Syncing with Lakehouse...")
        try:
            # Get Data
            self.s3.download_file(self.bucket_name, "production/current_state.csv", "data/macro/live_data.csv")
            # Get Model
            self.s3.download_file(self.bucket_name, "production/active_model.pth", "model_semantic_deploy.pth")
            # Get Journal
            self.download_journal()
            print("✅ Sync Complete.")
        except Exception as e:
            print(f"⚠️ Cloud Sync Warning: {e}")
    
    def upload_journal(self, local_path="epistemic_journal.json"):
        """Uploads cognitive journal to S3 for persistence"""
        s3_path = "production/journal.json"
        try:
            self.s3.upload_file(local_path, self.bucket_name, s3_path)
            # Also save versioned copy
            version_path = f"experiments/journal_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.json"
            self.s3.upload_file(local_path, self.bucket_name, version_path)
        except FileNotFoundError:
            pass  # Journal doesn't exist yet on first run
        except Exception as e:
            print(f"⚠️ Journal Upload Warning: {e}")
    
    def download_journal(self, local_path="epistemic_journal.json"):
        """Downloads cognitive journal from S3 to restore session"""
        s3_path = "production/journal.json"
        try:
            self.s3.download_file(self.bucket_name, s3_path, local_path)
            print("📔 Journal restored from cloud")
        except Exception as e:
            print(f"📔 No cloud journal found (fresh start)")


# Usage helper
if __name__ == "__main__":
    lake = WasabiLakehouse()
    lake.upload_dataset()
