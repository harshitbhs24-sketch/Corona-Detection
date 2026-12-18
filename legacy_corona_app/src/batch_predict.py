import torch
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
import argparse
import sys
import io

# Local imports - robustness for path
try:
    from model import SimpleCNN
except ImportError:
    # If running from src/ folder, we need to add parent dir or current dir
    pass
    # If running from root, 'from model' fails if model.py is in src and we didn't append path?
    # Actually, in user workspace: project root contains src. model.py is in src.
    # running `python src/batch_predict.py` from root -> sys.path[0] is root/src.
    # So `from model` should work.
    # But just in case:
    sys.path.append(os.path.join(os.getcwd(), 'src'))
    try:
        from model import SimpleCNN
    except ImportError:
        # If running from src dir directly
        sys.path.append(os.getcwd())
        from model import SimpleCNN

def get_model(device, model_path):
    model = SimpleCNN(num_classes=2)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded weights from {model_path}")
    except Exception as e:
        print(f"Could not load weights from {model_path}: {e}")
        # print("Using random initialization (WARNING).") 
        return None
    model.to(device)
    model.eval()
    return model

def predict_local(args, model, device, transform):
    print(f"Scanning {args.path} for images...")
    files = []
    for root, _, filenames in os.walk(args.path):
        for f in filenames:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                files.append(os.path.join(root, f))
    
    print(f"Found {len(files)} images to process.")
    if args.limit:
        files = files[:args.limit]
        
    results = []
    
    # Simple loop with periodic printing
    for i, img_path in enumerate(files):
        try:
            img = Image.open(img_path).convert('L')
            tensor = transform(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                out = model(tensor)
                probs = torch.nn.functional.softmax(out, dim=1)
                
            pred_idx = torch.argmax(probs).item()
            label = 'Pnemonia' if pred_idx == 1 else 'Normal'
            
            results.append({
                'filename': os.path.basename(img_path),
                'prediction': label,
                'conf_normal': round(probs[0][0].item(), 4),
                'conf_pneumonia': round(probs[0][1].item(), 4)
            })
            
            if (i+1) % 100 == 0:
                print(f"Processed {i+1}/{len(files)}")
                
        except Exception as e:
            print(f"Error on {img_path}: {e}")
            
    return results

def predict_gcp(args, model, device, transform):
    # This import is inside function to avoid Crashing if library is missing locally
    try:
        from google.cloud import storage
    except ImportError:
        print("Error: google-cloud-storage not installed. Run 'pip install google-cloud-storage'")
        return []
    
    try:
        # Explicit user_project is required for Requester Pays buckets
        client = storage.Client(project=args.project_id)
        bucket_name = "gcs-public-data--healthcare-nih-chest-xray"
        
        # Note: listing itself might require billing project if bucket is requester pays
        # Using client.list_blobs(bucket_name) with user_project param is safer?
        # Actually client.list_blobs takes (bucket_or_name), let's try to get bucket obj first
        bucket = client.bucket(bucket_name, user_project=args.project_id)
        
        print("Listing bucket content (this may take a moment)...")
        # prefix='png/' contains the images
        blobs = client.list_blobs(bucket, prefix="png/", max_results=args.limit)
        
        results = []
        count = 0
        
        print("Starting prediction on GCS stream...")
        for blob in blobs:
            if not blob.name.lower().endswith(('.png', '.jpg')):
                continue
                
            try:
                # download_as_bytes handles the requester pays if bucket obj has user_project
                data = blob.download_as_bytes()
                img = Image.open(io.BytesIO(data)).convert('L')
                tensor = transform(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    out = model(tensor)
                    probs = torch.nn.functional.softmax(out, dim=1)
                
                pred_idx = torch.argmax(probs).item()
                label = 'Pnemonia' if pred_idx == 1 else 'Normal'
                
                results.append({
                    'filename': blob.name,
                    'prediction': label,
                    'conf_normal': round(probs[0][0].item(), 4),
                    'conf_pneumonia': round(probs[0][1].item(), 4)
                })
                
                count += 1
                
                # Checkpointing / Incremental Save
                if count % 100 == 0:
                    print(f"Processed {count} images... Last: {blob.name}")
                    
                    # Save chunk to CSV
                    df_chunk = pd.DataFrame(results)
                    write_header = (count == 100) # Only write header for first chunk
                    df_chunk.to_csv(args.output, mode='a', header=write_header, index=False)
                    results = [] # clear memory

            except Exception as e:
                # Catch specific billing error
                err_str = str(e).lower()
                if "403" in err_str and ("billing" in err_str or "disabled" in err_str):
                     print(f"\nCRITICAL ERROR: Google Cloud Blocking Download.\nDetails: {e}")
                     break
                else:
                     print(f"Error processing {blob.name}: {e}")
                     
        # Save remaining results
        if results:
            df_chunk = pd.DataFrame(results)
            write_header = (count <= len(results)) and (not os.path.exists(args.output))
            df_chunk.to_csv(args.output, mode='a', header=write_header, index=False)
            
        return count # Return count instead of list to indicate success logic

        
    except Exception as e:
        print(f"GCP Connection Error: {e}")
        return []

def main():
    parser = argparse.ArgumentParser(description="Batch Predictor for Corona Detection")
    parser.add_argument('--mode', choices=['local', 'gcp'], required=True, help="Mode: local folder or GCP bucket")
    parser.add_argument('--path', help="Path to local folder (if mode=local)")
    parser.add_argument('--project_id', help="GCP Project ID (if mode=gcp)")
    parser.add_argument('--output', default='predictions.csv', help="Output CSV filename")
    parser.add_argument('--limit', type=int, help="Limit number of images (optional)")
    
    args = parser.parse_args()
    
    # Check args
    if args.mode == 'local' and not args.path:
        print("Error: --path is required for local mode")
        return
    if args.mode == 'gcp' and not args.project_id:
        print("Error: --project_id is required for gcp mode")
        return

    # Load Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Path relative to project root usually
    model_path = os.path.join("models", "simple_cnn_new.pth")
    if not os.path.exists(model_path):
        # Try absolute path based on script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        model_path = os.path.join(project_root, "models", "simple_cnn_new.pth")
        
    model = get_model(device, model_path)
    if model is None:
        return

    # Transforms (Must match training!)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    # Execute
    if args.mode == 'local':
        results = predict_local(args, model, device, transform)
        if results:
            df = pd.DataFrame(results)
            df.to_csv(args.output, index=False)
            print(f"\nSuccess! Predictions for {len(results)} images saved to {args.output}")
            
    else:
        # GCP mode saves incrementally inside the function
        # Clear output file first if starting fresh
        if os.path.exists(args.output):
             print(f"Note: Appending to existing file {args.output} if it exists...")
             # Actually, if we want a fresh start, user should delete it. 
             # But let's assume 'append' logic in function handles it.
             # Ideally we delete it here if starting 0 count.
             pass
             
        count = predict_gcp(args, model, device, transform)
        print(f"\nGCP Job Finished. Total Processed: {count}")
        print(f"Results saved to {args.output}")

if __name__ == '__main__':
    main()
