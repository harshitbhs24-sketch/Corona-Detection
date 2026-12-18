
import time
import os
import gc
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from . import config
from .gcp_utils import get_storage_client, get_bucket, list_blobs, download_blob_fast
from .model_utils import load_model, get_transforms
from .inference import predict_batch

import torch

def run_pipeline(args):
    """
    Main execution pipeline for GCP batch inference.
    """
    # 1. Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    model = load_model(config.MODEL_TYPE, config.MODEL_PATH, device)
    transform = get_transforms(config.IMAGE_SIZE)
    
    # 2. GCP Connection
    print(f"Connecting to GCP (Project: {args.project_id})...")
    client = get_storage_client(args.project_id)
    bucket = get_bucket(client, config.BUCKET_NAME, user_project=args.project_id)
    
    # 3. List Blobs
    print(f"Listing blobs (Limit: {config.TARGET_COUNT})...")
    blobs_iter = list_blobs(client, config.BUCKET_NAME, config.PREFIX, limit=config.TARGET_COUNT)
    
    # 4. Processing Loop
    results = []
    processed_count = 0
    current_batch_blobs = []
    current_batch_images = []
    
    output_file = args.output
    
    print("Starting Threaded Pipeline...")
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=config.DOWNLOAD_THREADS) as executor:
        active_futures = set()
        
        # Initial Population of tasks
        for _ in range(config.DOWNLOAD_THREADS * 2):
            try:
                blob = next(blobs_iter)
                active_futures.add(executor.submit(download_blob_fast, bucket, blob.name))
            except StopIteration:
                break
                
        pbar = tqdm(total=config.TARGET_COUNT)
        
        while active_futures:
            # Wait for at least one future to complete
            done, active_futures = wait(active_futures, return_when=FIRST_COMPLETED)
            
            for future in done:
                pbar.update(1)
                try:
                    name, img_bytes = future.result()
                    if name and img_bytes:
                        current_batch_blobs.append(name)
                        current_batch_images.append(img_bytes)
                        
                        # Trigger Batch Prediction
                        if len(current_batch_images) >= config.BATCH_SIZE:
                            batch_res = predict_batch(model, current_batch_images, device, transform)
                            
                            for bn, r in zip(current_batch_blobs, batch_res):
                                if r:
                                    r['filename'] = bn
                                    results.append(r)
                                    processed_count += 1
                                    
                            current_batch_blobs = []
                            current_batch_images = []
                            
                            # Periodic Save
                            if len(results) >= config.BATCH_SAVE:
                                save_results(results, output_file)
                                results = []
                                gc.collect()
                                
                except Exception as e:
                    # print(f"Error in future: {e}")
                    pass
                
                # Schedule Next Task
                try:
                    blob = next(blobs_iter)
                    active_futures.add(executor.submit(download_blob_fast, bucket, blob.name))
                except StopIteration:
                    pass
                    
    # Final Flush
    if current_batch_images:
        batch_res = predict_batch(model, current_batch_images, device, transform)
        for bn, r in zip(current_batch_blobs, batch_res):
            if r:
                r['filename'] = bn
                results.append(r)

    if results:
        save_results(results, output_file)
        
    pbar.close()
    duration = time.time() - start_time
    print(f"Done. Processed {processed_count} images in {duration:.2f}s.")

def save_results(results, file_path):
    df = pd.DataFrame(results)
    header = not os.path.exists(file_path)
    df.to_csv(file_path, mode='a', header=header, index=False)
    print(f"Saved {len(results)} rows to {file_path}")
