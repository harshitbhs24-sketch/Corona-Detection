
# 🧬 CoronaDetect AI (v2.5.0-ULTRA)

**Advanced Diagnostic Neural Network System**

CoronaDetect is a state-of-the-art AI application designed to detect Pneumonia and COVID-19 markers from Chest X-Ray images. It features a futuristic, "Sci-Fi Medical" web interface powered by React and a robust FastAPI backend serving multiple deep learning models.

---

## ✨ Features

*   **Dual Inference Engine**:
    *   **Standard CNN**: Lightweight, high-speed model for rapid screening (~12ms latency).
    *   **ResNet-18 Pro**: Deep residual network for maximum diagnostic accuracy (~98.5%).
*   **Futuristic UI/UX**:
    *   **3D Tilt Cards**: Interactive model selection with physics-based hover effects.
    *   **Neural Background**: Living, animated neural network visualization.
    *   **Cyber-Grid**: Immersive tech-atmosphere with moving grid overlays.
    *   **Typewriter Effects**: Cinematic text animations.
*   **Real-time Analysis**:
    *   **Laser Scan**: Animated scanning effect during inference.
    *   **Confidence Gauges**: Detailed breakdown of "Normality" vs. "Pathology" scores.
*   **One-Click Launch**: innovative `run_app.py` script manages the entire full-stack environment.

---

## 🚀 Quick Start

### 1. Prerequisites
*   Windows OS (Preferred)
*   Python 3.8+
*   Node.js & npm (for building frontend updates, though built files are served)

### 2. Installation
Ensure you have the Python dependencies installed:
```bash
pip install -r requirements.txt
```

### 3. Model Setup (Crucial ⚠️)
Due to GitHub file size limits, the trained model weights are **not** included in this repository. 

**Option A: Automated Download (If hosted)**
```bash
python scripts/fetch_weights.py
```

**Option B: Manual Setup**
1.  Download `simple_cnn_new.pth` and `resnet18_best.pth` from [External Storage Link].
2.  Place them in the `/models` directory.


### 3. Launching the System
We have engineered a unified launcher that handles both the Backend (FastAPI) and Frontend (Vite) servers automatically.

**Simply run:**
```powershell
python run_app.py
```

*   The system will initialize the Neural Link.
*   The web interface will automatically open in your default browser at `http://localhost:5173`.
*   Press `Ctrl+C` in the terminal to gracefully shut down all systems.

---

## 🏗️ Technical Architecture

### **Backend (`/backend`)**
*   **Framework**: FastAPI (High-performance Async Python)
*   **Inference**: PyTorch (CPU/CUDA)
*   **Endpoints**:
    *   `POST /predict`: Handles image upload, preprocessing, and model inference.

### **Frontend (`/frontend`)**
*   **Framework**: React + Vite
*   **Styling**: Tailwind CSS v4 + Framer Motion
*   **Visuals**: Custom Canvas API for particles, CSS3D for tilt effects.

### **Core AI (`/src`)**
*   `model_utils.py`: Logic to load/switch between `SimpleCNN` and `ResNet18`.
*   `inference.py`: Optimized prediction pipelines.

---

## 🛡️ Credits

**Engineered by Harshit @ AlgoNest**
*   *Algorithm & Neural Architecture Design*
*   *Full-Stack Implementation*
*   *UI/UX "Clinical Futurism" Design*
