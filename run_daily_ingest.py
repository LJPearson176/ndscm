import os
import sys
import logging
from datetime import datetime
import subprocess

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("daily_ingest.log"),
        logging.StreamHandler()
    ]
)

def run_daily_job():
    logging.info("🚀 Starting Daily Ingestion Job...")
    
    # 1. Check Environment
    if not os.getenv("FRED_API_KEY"):
        logging.warning("⚠️ FRED_API_KEY not found. Attempting to load from .env or assume set.")
    
    if not os.getenv("WASABI_ACCESS_KEY"):
        logging.warning("⚠️ WASABI_ACCESS_KEY not found. Upload might fail.")
        
    start_time = datetime.now()
    
    # 2. Run Ingestion Script (as subprocess to ensure clean state or use same venv)
    # We assume we are running in the correct python environment
    cmd = [sys.executable, "-m", "src.tools.ingest_macro"]
    
    try:
        logging.info(f"Executing: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logging.info("✅ Ingestion & Upload Complete.")
        logging.info(f"Output:\n{result.stdout}")
    except subprocess.CalledProcessError as e:
        logging.error("❌ Job Failed.")
        logging.error(f"Error Output:\n{e.stderr}")
        sys.exit(1)
        
    duration = datetime.now() - start_time
    logging.info(f"🏁 Job finished in {duration}.")

if __name__ == "__main__":
    run_daily_job()
