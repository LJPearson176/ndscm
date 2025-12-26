import os
import torch
import shutil
import boto3
from streaming import MDSWriter
from tqdm import tqdm
import multiprocessing

# Configuration
LOCAL_INPUT_DIR = "raw_data/nuplan_mini"  # Assume raw .pt files here
LOCAL_SHARD_DIR = "shards_cache"
BUCKET_NAME = "ndscm-nuplan-1tb"
REMOTE_PREFIX = "shards"
S3_ENDPOINT = "https://s3.us-east-1.wasabisys.com"

# Credentials (Should be env vars, but using provided for this script execution as requested via env)
ACCESS_KEY = os.getenv("WASABI_ACCESS_KEY", "7CAA5RCM4ZE1B5UB7NWK")
SECRET_KEY = os.getenv("WASABI_SECRET_KEY", "PBbS8I3jgNeYnSiNzoEPi2u0HtNYfLBm8E1Ai4tL")

def get_s3_client():
    return boto3.client(
        's3',
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY
    )

def create_mock_data_if_empty():
    """Generates dummy .pt files if input dir is empty for testing."""
    os.makedirs(LOCAL_INPUT_DIR, exist_ok=True)
    if not os.listdir(LOCAL_INPUT_DIR):
        print(f"Generating mock data in {LOCAL_INPUT_DIR}...")
        for i in range(100):
            # Simulate (Time, Nodes, Features)
            data = torch.randn(50, 20, 4) 
            torch.save(data, os.path.join(LOCAL_INPUT_DIR, f"trajectory_{i}.pt"))

def iterate_local_data():
    """Generator yielding dictionary samples."""
    files = sorted([f for f in os.listdir(LOCAL_INPUT_DIR) if f.endswith('.pt')])
    for f in files:
        path = os.path.join(LOCAL_INPUT_DIR, f)
        data = torch.load(path)
        # MDS expects bytes or serializable types
        # We verify we can convert tensor to bytes directly or allow MDS to handle numpy
        # For simplicity, we convert to numpy and let MDSWriter handles pickling if needed,
        # or better: simply store as raw bytes via pickle dumps to be safe.
        import pickle
        yield {
            "trajectory": pickle.dumps(data)
        }

def convert_to_mds():
    """Writes raw data to local MDS shards."""
    if os.path.exists(LOCAL_SHARD_DIR):
        shutil.rmtree(LOCAL_SHARD_DIR)
    
    columns = {"trajectory": "bytes"}
    
    print(f"Writing MDS shards to {LOCAL_SHARD_DIR}...")
    with MDSWriter(out=LOCAL_SHARD_DIR, columns=columns, compression="zstd:7") as out:
        for sample in iterate_local_data():
            out.write(sample)

def upload_to_wasabi():
    """Uploads generated shards to Wasabi S3."""
    s3 = get_s3_client()
    
    print(f"Uploading shards to s3://{BUCKET_NAME}/{REMOTE_PREFIX}/ ...")
    
    files = []
    for root, _, filenames in os.walk(LOCAL_SHARD_DIR):
        for filename in filenames:
            file_path = os.path.join(root, filename)
            rel_path = os.path.relpath(file_path, LOCAL_SHARD_DIR)
            files.append((file_path, rel_path))
            
    for local_path, rel_path in tqdm(files):
        s3_key = f"{REMOTE_PREFIX}/{rel_path}"
        
        # Check if exists (Idempotency)
        try:
            s3.head_object(Bucket=BUCKET_NAME, Key=s3_key)
            print(f"Skipping {rel_path} (already exists)")
        except:
            # Upload
            s3.upload_file(local_path, BUCKET_NAME, s3_key)

if __name__ == "__main__":
    create_mock_data_if_empty()
    convert_to_mds()
    upload_to_wasabi()
    print("✅ Upload Complete.")
