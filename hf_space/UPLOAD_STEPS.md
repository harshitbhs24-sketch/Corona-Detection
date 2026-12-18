# Uploading this folder to the Hugging Face Space

Space: **harshitAlgoNest/mlee-medical-ai** (SDK: Gradio). Nothing here has been uploaded; you do it yourself with your own login.
**Never share your access token with anyone (including Claude).**

## What is in this folder (230 MB, about 70 files)

| Path | Size | Notes |
|---|---|---|
| `README.md` | 1.5 KB | Space card + YAML header (title, sdk gradio 6.32.0, app_file app.py) |
| `app.py`, `requirements.txt` | 2 KB, 0.2 KB | entry point (serves the website on port 7860), CPU torch |
| `website/backend/server.py` + `samples/` | 24 small JPG samples | API |
| `website/frontend/` | ~60 KB | the site (HTML/CSS/JS) |
| `code/mlee/` | ~60 KB | model definitions + gate helpers |
| `models/v2/*_resnet18.pth` (4 files) | **42.7 MB each** | over 10 MB -> needs git/LFS or the `hf` CLI |
| `models/v2/*_simple_cnn.pth` (4 files) | 1.4 MB each | |
| `models/v2/*_resnet18_ood.npz` (4), `calibration.json` | 2.1 MB each, 0.4 KB | |
| `models/modality_gate.joblib` | 17 KB | |
| `torch_hub/checkpoints/resnet18-f37072fd.pth` | **44.7 MB** | ImageNet weights for the modality gate (offline-safe); over 10 MB |
| `results/` | ~1.2 MB | metrics, calibration, stress-test JSON, PCA plots |

Five files are over 10 MB, so the web page's drag-and-drop will not take them. Use **Route B (recommended)** or Route A + the CLI for the big files.

## Step 0: create the Space (once)

1. Go to https://huggingface.co/new-space and sign in.
2. Owner: `harshitAlgoNest`; Space name: `mlee-medical-ai`; License: MIT (or your choice).
3. Select SDK: **Gradio**; template: **Blank**.
4. Hardware: on the page the free choices are shown as **ZeroGPU (Free)** (CPU Basic is greyed out for your account). Choose **ZeroGPU**. The app only uses the CPU, and it contains a small `@spaces.GPU` health-check function so ZeroGPU finds one at start-up. If the build log complains about torch or `@spaces.GPU`, send me the last 30 lines.
5. Visibility: Public (or Private while testing). Click **Create Space**.

## Route A: web page drag-and-drop (small files only)

1. Open the Space -> **Files** tab -> **Contribute** -> **Upload files**.
2. Drag the contents of `hf_space\` **except** these five big files: `models/v2/*__resnet18.pth` (4 files) and `torch_hub/checkpoints/resnet18-f37072fd.pth`.
   Keep the folder structure: drag the folders `website`, `code`, `models` (without the `.pth` files above), `results`, plus `app.py`, `requirements.txt`, `README.md`.
3. Commit message: "initial upload (without big weights)" -> **Commit changes to main**.
4. Then upload the five big files with the CLI (next section).

## Route B (recommended): Hugging Face CLI - uploads everything, big files included

Run these in PowerShell on this laptop. They use your own login; nothing is shared.

```bash
pip install -U huggingface_hub
```
```bash
hf auth login
```
(it opens a prompt; create a token at https://huggingface.co/settings/tokens with **Write** permission and paste it into that prompt yourself)
```bash
cd D:\MLEE-Project\hf_space
```
```bash
hf upload harshitAlgoNest/mlee-medical-ai . . --repo-type space --commit-message "Upload MLEE Space"
```
(older versions of the CLI are called `huggingface-cli`: replace `hf` with `huggingface-cli` and `hf auth login` with `huggingface-cli login`.)

This uploads the whole folder, using LFS automatically for large files. To upload only the five big files after Route A:
```bash
hf upload harshitAlgoNest/mlee-medical-ai models/v2 models/v2 --repo-type space --include "*__resnet18.pth"
```
```bash
hf upload harshitAlgoNest/mlee-medical-ai torch_hub torch_hub --repo-type space
```

## Route C: git + Git LFS

```bash
git lfs install
```
```bash
git clone https://huggingface.co/spaces/harshitAlgoNest/mlee-medical-ai D:\mlee-space
```
(git asks for your username and, as the password, a **Write** access token - paste it only into that prompt)
Copy everything from `D:\MLEE-Project\hf_space\` into `D:\mlee-space\`, then:
```bash
cd D:\mlee-space
```
```bash
git lfs track "*.pth" "*.npz"
```
```bash
git add .gitattributes . ; git commit -m "Upload MLEE Space" ; git push
```

## After the upload

1. Open the Space page; the **Logs** tab shows the build (installing torch CPU takes a few minutes). Status turns **Running**.
2. The website is at the Space's main page. Test: Analyze -> pick a sample -> Analyze; Results and Training pages should load.
3. If the build fails, open **Logs** and send me the last 30 lines.

## Notes

- First prediction after a restart is slower (models load lazily).
- The site shows "Research demo ... not a medical diagnosis" at the top of every page and in the Space README.
- Users can upload images to a public Space; the README warns not to upload real patient images. Keep the Space Private if in doubt.
- `requirements.txt` has no pinned torch on purpose: ZeroGPU Spaces need the platform-compatible (CUDA) torch build, and the models are plain state dicts that load on any recent torch.
- Fonts and charts load from Google Fonts / cdnjs, so the visitor's browser needs internet.

