
# 🏗️ System Architecture & Stack Overview

## 1. High-Level Design
The **CoronaDetect AI** system is architected as a modern, decoupled **Full-Stack Application** designed for high availability and low-latency inference. It follows the **Client-Server** model where:

*   **Frontend (Client)**: A React-based Single Page Application (SPA) that acts as the presentation layer. It handles user interaction, file uploads, and visualization of results using WebGL animations.
*   **Backend (Server)**: A FastAPI-based RESTful service that acts as the logic layer. It manages model lifecycles, image preprocessing, and GPU-accelerated inference.
*   **Communication**: The frontend and backend communicate over HTTP/1.1 via a REST API (`POST /predict`), with CORS enabled for local development security.

---

## 2. Technology Stack

### **A. User Interface (Frontend)**
*   **Core Framework**: **React 18** (via Vite). Selected for its component-based architecture and efficient Virtual DOM.
*   **Build Tool**: **Vite**. Chosen for its blazing fast Hot Module Replacement (HMR) and optimized production builds using Rollup.
*   **Styling Engine**: **Tailwind CSS v4**. A utility-first CSS framework that allows for rapid UI development and small bundle sizes.
*   **Animation**: **Framer Motion**. Powered the complex UI transitions (Tilt Cards, Modals).
*   **Graphics**: **HTML5 Canvas API**. Used for the "Neural Network" background particle system (no external heavy libraries like Three.js needed).
*   **HTTP Client**: **Axios**. Handles multipart/form-data requests for image uploads.

### **B. Application Server (Backend)**
*   **Framework**: **FastAPI**. A modern, high-performance web framework for building APIs with Python 3.6+. It is based on standard Python type hints.
*   **ASGI Server**: **Uvicorn**. A lightning-fast ASGI server implementation, using `uvloop` and `httptools`.
*   **Concurrency**: Uses Python's `async`/`await` syntax to handle non-blocking I/O operations (like file reading) efficiently.

### **C. Machine Learning Core**
*   **Deep Learning Framework**: **PyTorch**. The industry standard for research and deployment.
    *   *Reasoning*: Dynamic computational graphs allow for flexible debugging and efficient model serialization (`.pth` files).
*   **Computer Vision**: **Torchvision**. Provides the model architectures (ResNet) and image transformation primitives.
*   **Image Processing**: **Pillow (PIL)**. Used for opening, converting (Grayscale/RGB), and resizing raw image bytes before tensor conversion.

---

## 3. Directory Structure Rationale

```
project_root/
├── backend/                # API Server Layer
│   └── api.py              # Entry point for FastAPI, defines endpoints & lifespan
├── frontend/               # UI Client Layer
│   ├── src/
│   │   ├── components/     # Reusable UI widgets (TiltCard, NeuralBackground)
│   │   └── App.jsx         # Main application logic & state management
│   └── vite.config.js      # Frontend build configuration
├── src/                    # Shared ML Logic Layer
│   ├── model.py            # Definition of SimpleCNN architecture
│   ├── model_resnet.py     # Definition of ResNet18 architecture
│   ├── model_utils.py      # Factory patterns for loading models & transforms
│   ├── inference.py        # Optimized, batch-ready prediction pipeline
│   └── config.py           # Centralized constraints (Image size, paths)
├── models/                 # Binary Model Artifacts (.pth weights)
└── run_app.py              # Unified Process Orchestrator
```

### **Design Principles applied:**
1.  **Separation of Concerns**: The API code (`backend`) depends on the ML logic (`src`), but the ML logic is agnostic of the API. This allows `src` to be used in training scripts, CLI tools, or other APIs without change.
2.  **Atomic Components**: The frontend is broken down into small, single-responsibility files (e.g., `TiltCard.jsx` handles *only* the 3D hover effect).
3.  **Config-Driven**: Hardcoded values (image dimensions, paths) are extracted to `src/config.py` to prevent "magic number" bugs.

---

## 4. Execution Flow
When you run `python run_app.py`:
1.  **Process Orchestration**: The script uses Python's `subprocess` module to spawn two independent child processes:
    *   Process 1: `uvicorn backend.api:app --port 8000` (Backend)
    *   Process 2: `npm run dev` (Frontend)
2.  **Lifecycle Management**: The script monitors both processes. If you press `Ctrl+C`, it catches the `KeyboardInterrupt` signal and gracefully terminates both child servers to prevent zombie processes.
3.  **Auto-Launch**: It waits a few seconds for the servers to bind to their ports, then uses the OS default browser (`webbrowser` module) to open `http://localhost:5173`.
