
import os
import requests
import sys

# Define the models and their remote URLs
# TODO: Replace these placeholders with actual hosted links (Google Drive, Hugging Face, S3)
MODEL_URLS = {
    "simple_cnn_new.pth": "https://huggingface.co/harshitAlgoNest/CoronaDetect-Models/resolve/main/simple_cnn_new.pth",
    "resnet18_best.pth": "https://huggingface.co/harshitAlgoNest/CoronaDetect-Models/resolve/main/resnet18_best.pth"
}

DEST_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

def download_file(url, dest_path):
    print(f"Downloading {url} to {dest_path}...")
    try:
        # Stream download to handle large files
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))
            downloaded = 0
            
            with open(dest_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
                    # Simple progress bar
                    if total_size > 0:
                        percent = int(50 * downloaded / total_size)
                        sys.stdout.write(f"\r[{'=' * percent}{' ' * (50 - percent)}] {int(downloaded/total_size*100)}%")
                        sys.stdout.flush()
        print("\nDownload complete!")
    except Exception as e:
        print(f"\nFailed to download {url}: {e}")

def main():
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)
        print(f"Created directory: {DEST_DIR}")

    for filename, url in MODEL_URLS.items():
        dest_path = os.path.join(DEST_DIR, filename)
        if os.path.exists(dest_path):
            print(f"Checking {filename}: Found.")
        else:
            print(f"Checking {filename}: Missing.")
            if "your-storage-host" in url:
                print(f"⚠️  WARNING: You haven't set a valid download URL for {filename} yet.")
                print("   Please host the model file (e.g. on Google Drive) and update scripts/fetch_weights.py")
            else:
                download_file(url, dest_path)

if __name__ == "__main__":
    main()
