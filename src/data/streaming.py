import os
import torch
import pickle
from streaming import StreamingDataset
from typing import Any

class NuPlanWasabiStream(StreamingDataset):
    """
    Infinite Buffer Dataset connecting to Wasabi S3.
    """
    def __init__(self, batch_size: int = 1, cache_limit: str = "5gb"):
        # Credentials
        # In a real cluster, these might be mounted secrets.
        # Here we pass them via env or rely on what's set in the docker container.
        
        BUCKET = "ndscm-nuplan-1tb"
        REMOTE = f"s3://{BUCKET}/shards/"
        LOCAL = "/tmp/ndscm_cache"
        ENDPOINT = os.getenv("S3_ENDPOINT_URL", "https://s3.us-east-1.wasabisys.com")
        
        # NOTE: MosaicML Streaming uses standard AWS env vars if present.
        # We need to ensure boto3/s3 logic uses the correct endpoint.
        # 'streaming' library has extensive configuration options.
        # To force custom S3 endpoint, we usually pass it in 'storage_options' if supported,
        # or rely on boto3 patching/config.
        
        # For this MVP, we rely on the standard `local` and `remote` args.
        # To support Wasabi (non-AWS endpoint), we might need to set AWS_ENDPOINT_URL env var
        # or configure valid boto session params.
        
        super().__init__(
            local=LOCAL,
            remote=REMOTE,
            split=None,
            shuffle=True,
            predownload=batch_size * 4,
            keep_zip=False,
            # Limits the local cache size to enforce "Infinite Buffer" strategy on small disk
            cache_limit=cache_limit 
        )

    def __getitem__(self, idx: int) -> torch.Tensor:
        sample = super().__getitem__(idx)
        # Deserialize
        trajectory_bytes = sample["trajectory"]
        trajectory_tensor = pickle.loads(trajectory_bytes)
        return trajectory_tensor
