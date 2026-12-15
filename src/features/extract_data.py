"""Extract raw CSVs from archive into data/raw/."""

import zipfile
import os
import time
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger("DataExtractor")

def extract_archive_files(zip_path: str = "rasje-osfstorage-archive.zip", output_dir: str = "data/raw"):
    os.makedirs(output_dir, exist_ok=True)
    files_to_extract = ["node.csv", "Transactions/order_train.csv"]
    
    with zipfile.ZipFile(zip_path, "r") as z:
        for f in files_to_extract:
            target_name = os.path.basename(f)
            target_path = os.path.join(output_dir, target_name)
            
            if os.path.exists(target_path):
                logger.info(f"File already exists: {target_path} ({os.path.getsize(target_path)/1024**2:.1f} MB)")
                continue
                
            logger.info(f"Extracting {f} -> {target_path}...")
            t0 = time.time()
            with z.open(f) as source, open(target_path, "wb") as target:
                while True:
                    chunk = source.read(64 * 1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            logger.info(f"Extracted {target_name} in {time.time()-t0:.1f}s ({os.path.getsize(target_path)/1024**2:.1f} MB)")

if __name__ == "__main__":
    extract_archive_files()
