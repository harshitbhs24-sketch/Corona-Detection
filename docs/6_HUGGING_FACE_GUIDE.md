
# ☁️ Hugging Face Hosting Guide

This guide explains how to host your large model weights (`.pth` files) on Hugging Face for free, so users can download them easily.

---

## 1. Why Hugging Face?
*   **Unlimited Storage**: Free hosting for large ML models.
*   **Fast Downloads**: Global CDN.
*   **Versioning**: Git-based version control for your weights.

---

## 2. Setup Steps

### **Step A: Create Account**
1.  Go to [huggingface.co](https://huggingface.co/) and Sign Up.
2.  Go to **Settings** -> **Access Tokens**.
3.  Click **Create New Token**.
4.  Type: `Write` (Select "Write" permissions).
5.  Copy the token (starts with `hf_...`).

### **Step B: Upload Models (Automated)**
We have created a script to handle this for you.

1.  Run the uploader:
    ```bash
    python scripts/upload_to_hf.py
    ```
2.  Paste your **Token** when asked.
3.  Enter your **Username** and a desired **Repository Name** (e.g., `CoronaDetect-Weights`).
4.  Wait for the upload to complete.

### **Step C: Get the Download Links**
Once uploaded:
1.  Go to your new Model page (e.g., `huggingface.co/username/CoronaDetect-Weights`).
2.  Click on the **"Files and versions"** tab.
3.  Find `simple_cnn_new.pth`.
4.  **Right Click** the download arrow (↓) and select **"Copy Link Address"**.
    *   *The link should look like*: `https://huggingface.co/username/repo/resolve/main/simple_cnn_new.pth`

---

## 3. Update the Project
Now that your models are online, update the `fetch_weights.py` script so others can download them.

1.  Open `scripts/fetch_weights.py`.
2.  Update the `MODEL_URLS` dictionary:

```python
MODEL_URLS = {
    "simple_cnn_new.pth": "PASTE_YOUR_COPIED_LINK_HERE",
    "resnet18_best.pth": "PASTE_YOUR_OTHER_LINK_HERE"
}
```

---

## 4. Manual Upload (Alternative)
If the script fails, you can upload manually via the browser:
1.  Create a new Model repo on the website.
2.  Click "Files and versions".
3.  Click "Add file" -> "Upload files".
4.  Drag and drop your `.pth` files from the `models/` folder.
5.  Commit changes.
