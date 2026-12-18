
# 🧠 Data Processing & Model Pipeline

This document details the exact lifecycle of an image in the **CoronaDetect AI** system, from the moment a user selects a file to the final diagnostic prediction.

---

## 1. Data Ingestion (Frontend -> Backend)
**Goal**: Securely transfer a user's image file to the Python inference engine.

1.  **Selection**: The user selects a file (JPG, PNG) via the `<input type="file">` html element in `App.jsx`.
2.  **FormData Creation**: A JavaScript `FormData` object is created. The raw file blob is appended under the key `'file'`.
    *   *Why FormData?*: It sets the `Content-Type` header to `multipart/form-data`, which is the standard method for binary file uploads over HTTP.
3.  **Transmission**: `axios.post` sends this payload to `http://localhost:8000/predict`.

---

## 2. Preprocessing Pipeline (Backend)
**Goal**: Normalizing chaotic real-world inputs into a standardized format the Neural Network understands.

The code for this is located in `src/inference.py` and `src/model_utils.py`.

### **Step A: Decoding**
*   **Input**: Raw bytes stream.
*   **Action**: `Image.open(io.BytesIO(img_bytes))`
*   **Transformation**: The image is converted to **Grayscale (Mode 'L')**.
    *   *Scientific Reason*: X-Rays are monochromatic. Color channels (RGB) contain redundant information that increases computational load 3x without adding diagnostic value.

### **Step B: Transformations (`get_transforms`)**
Before entering the model, the image undergoes a strict transformation chain:

1.  **Resize (`224x224`)**:
    *   The models (SimpleCNN & ResNet) expect a fixed input dimensionality. Use of `224x224` is standard in computer vision (derived from ImageNet standards).
2.  **ToTensor**:
    *   Converts a PIL Image (Integer 0-255) to a PyTorch Floating Point Tensor (Float 0.0-1.0).
    *   Shape changes from `(H, W)` to `(Channels=1, Height=224, Width=224)`.
3.  **Normalize**:
    *   **Formula**: `(pixel - mean) / std`
    *   **Values**: `mean=[0.5]`, `std=[0.5]`
    *   **Result**: Pixel values are shifted from range `[0, 1]` to range `[-1, 1]`.
    *   *Why?*: Neural networks converge significantly faster when inputs are centered around zero (Zero-Mean Centering). It prevents gradients from exploding/vanishing during training.

---

## 3. Model 1: Simple CNN (The Speedster)
**Architecture Defined in**: `src/model.py`

This is a custom-built, lightweight Convolutional Neural Network.

### **Structure:**
1.  **Convolutional Layer 1**:
    *   Standard 3x3 Filters.
    *   **ReLU Activation**: Introduces non-linearity.
    *   **MaxPooling**: Downsamples spatial dimensions (reduces size by half) to reduce computation.
2.  **Convolutional Layer 2**:
    *   Deeper feature extraction.
3.  **Fully Connected Layers (Dense)**:
    *   Flattens the 2D feature maps into a 1D vector.
    *   Classifies into 2 outputs (Normal, Pneumonia).

**Performance Profile**:
*   **Pros**: Extremely fast inference (<15ms). Low memory footprint.
*   **Cons**: May miss subtle patterns in complex cases compared to ResNet.

---

## 4. Model 2: ResNet-18 (The Expert)
**Architecture Defined in**: `src/model_resnet.py`

We utilize a **ResNet-18 (Residual Network)**, a famous architecture that solved the "Vanishing Gradient" problem in deep networks.

### **The "Residual" Magic**
In standard deep networks, signal gets lost as it passes through many layers. ResNet introduces **Skip Connections**:
*   The input to a layer is added directly to its output: `output = layer(input) + input`.
*   This allows the network to learn "residuals" (delta changes) rather than relearning the entire signal.
*   **Impact**: We can stack 18 layers without performance degradation, allowing the model to learn highly abstract features (like specific texture patterns of lung opacity).

### **Modification for this Project**:
*   Standard ResNet takes 3-channel (RGB) images. 
*   **Our Hack**: We modified the first convolutional layer (`conv1`) to accept **1-channel (Grayscale)** input to match our X-ray data.

---

## 5. Inference & Output
1.  **Forward Pass**: The normalized tensor `(1, 1, 224, 224)` acts as the input batch.
2.  **Logits**: The model outputs raw "logits" (e.g., `[2.5, -0.1]`).
3.  **Softmax**: We apply `torch.nn.functional.softmax` to convert logits into probabilities.
    *   Example: `[0.93, 0.07]` -> "93% Normal, 7% Pneumonia".
4.  **Response**: The JSON result is sent back to the frontend, which handles the coloring (Green/Red) and the "Confidence Score" animation.
