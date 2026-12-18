
# 💻 API Reference Documentation

This document serves as the technical specification for the **CoronaDetect REST API**. It is intended for developers who wish to integrate this inference engine into third-party applications (e.g., Mobile Apps, Hospital HIS Systems).

---

## Base URL
*   **Development**: `http://localhost:8000`
*   **Production**: `https://api.coronadetect.algonest.com` (Example)

---

## 1. System Health Check

**Endpoint**: `GET /`

Used by load balancers and uptime monitors to verify the API is responsive.

**Response**:
```json
{
  "status": "online",
  "message": "Corona Detection API is running"
}
```

---

## 2. Prediction Endpoint

**Endpoint**: `POST /predict`

The core inference gateway. Accepts a medical image and returns a diagnostic probability distribution.

### **Request Parameters** (Multipart/Form-Data)

| Key | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `file` | `File` (Binary) | **Yes** | The image file to analyze. <br> **Supported Formats**: `.jpg`, `.jpeg`, `.png`. <br> **Max Size**: 10MB (recommended). |
| `model_type` | `String` | **Yes** | The inference engine ID. <br> **Options**: <br> • `"simple_cnn"` (Fast, Screening) <br> • `"resnet18"` (High Accuracy, Clinical) |

### **Example Request (cURL)**
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@/path/to/chest_xray.png" \
     -F "model_type=resnet18"
```

### **Successful Response (200 OK)**

Returns a JSON object containing the classification verdict and confidence metrics.

```json
{
  "prediction": "Pnemonia",
  "conf_normal": 0.0245,
  "conf_pneumonia": 0.9755
}
```

**Field Definition**:
*   `prediction`: The categorical label with the highest probability (`"Normal"` or `"Pnemonia"`).
*   `conf_normal`: A float `[0.0 - 1.0]` representing the probability that the image is healthy.
*   `conf_pneumonia`: A float `[0.0 - 1.0]` representing the probability that the image contains pathological opacities.

### **Error Responses**

**400 Bad Request**
Occurs if the file is corrupted, the format is unsupported, or the image contains no decipherable data.
```json
{
  "detail": "Could not process image"
}
```

**500 Internal Server Error**
Occurs if the model failed to load into memory or an unhandled exception occurred during tensor processing.
```json
{
  "detail": "Model model_xyz not supported"
}
```

---

## 3. Implementation Details

### **Concurrency Model**
The API is built on **FastAPI**, which utilizes Python's `asyncio`.
*   **I/O Bound Operations**: reading the uploaded file from the socket is `await`ed, allowing the CPU to handle other requests while the file uploads.
*   **CPU Bound Operations**: The actual model inference (`model(tensor)`) is a blocking CPU/GPU operation. In a production setting with high load, this should be offloaded to a `Celery` worker queue to prevent blocking the main event loop.

### **Security Notes**
*   **CORS**: Currently configured to allow `*` (All Origins) for development ease. In production, this **MUST** be restricted to the specific domain of the frontend application.
*   **Input Validation**: The system relies on `PIL.Image.open()` to validate the file is an image. It inherently rejects non-image executables, providing a layer of security against malicious file uploads.

---

## 4. Integration Guide (Python Client)

Here is a snippet to call the API from another Python script using `requests`:

```python
import requests

url = "http://localhost:8000/predict"
file_path = "patient_scan_001.png"

with open(file_path, "rb") as f:
    payload = {
        "model_type": "resnet18"
    }
    files = {
        "file": (file_path, f, "image/png")
    }
    
    response = requests.post(url, data=payload, files=files)
    
    if response.status_code == 200:
        result = response.json()
        print(f"Diagnosis: {result['prediction']}")
        print(f"Confidence: {result['conf_pneumonia']*100:.2f}%")
    else:
        print("Error:", response.text)
```
