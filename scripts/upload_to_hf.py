
import os
from huggingface_hub import HfApi, login

def upload_models():
    print("🚀 Hugging Face Model Uploader")
    print("--------------------------------")
    
    # 1. Get Token
    token = input("Paste your Hugging Face Write Token: ").strip()
    if not token:
        print("Token is required.")
        return

    # 2. Login
    try:
        login(token=token, add_to_git_credential=True)
        print("✅ Logged in successfully.")
    except Exception as e:
        print(f"❌ Login failed: {e}")
        return

    # 3. Repository Details
    username = input("Enter your HF Username: ").strip()
    repo_name = input("Enter new Repo Name (e.g., corona-detect-models): ").strip()
    repo_id = f"{username}/{repo_name}"
    
    api = HfApi()

    # 4. Create Repo
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        print(f"✅ Repository ready: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"❌ Failed to create repo: {e}")
        return

    # 5. Upload Files
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    
    print(f"\nUploading models from: {models_dir}")
    print("This might take a while depending on your internet speed...")

    try:
        api.upload_folder(
            folder_path=models_dir,
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=[".DS_Store", "*.txt"] # Upload everything else
        )
        print("\n🎉 Success! Your models are uploaded.")
        print(f"👉 Direct Link: https://huggingface.co/{repo_id}/tree/main")
        print("\nNEXT STEP: Copy the 'Raw' download links of your .pth files and paste them into 'scripts/fetch_weights.py'")
    except Exception as e:
        print(f"❌ Upload failed: {e}")

if __name__ == "__main__":
    upload_models()
