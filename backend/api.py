

import sys
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch

# Add parent directory to path to access src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.model_utils import load_model, get_transforms
from src.inference import predict_batch

# Global Model Storage
models = {}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
transform = get_transforms(config.IMAGE_SIZE)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Context manager for the application lifespan.
    
    Handles the loading of AI models upon startup and ensures proper 
    resource cleanup (GPU cache clearing) upon shutdown.
    
    Models Loaded:
    - SimpleCNN (simple_cnn): Fast, lightweight model.
    - ResNet18 (resnet18): Deep residual network for higher accuracy.
    """
    print(f"Loading models on {device}...")
    try:
        # Load Simple CNN
        models["simple_cnn"] = load_model("SimpleCNN", config.MODEL_PATH, device)
        
        # Load ResNet
        models["resnet18"] = load_model("ResNet18", config.RESNET_PATH, device)
        
        print("Models loaded successfully.")
    except Exception as e:
        print(f"Error loading models: {e}")
    
    yield
    
    # Clean up
    models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

app = FastAPI(title="Corona Detection API", lifespan=lifespan)

# CORS Config - Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Health check endpoint to verify API status."""
    return {"status": "online", "message": "Corona Detection API is running"}

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_type: str = Form(...) # 'simple_cnn' or 'resnet18'
):
    """
    Perform inference on an uploaded image using the selected model.

    Args:
        file (UploadFile): The image file to analyze (JPG/PNG).
        model_type (str): The key of the model to use ('simple_cnn' or 'resnet18').

    Returns:
        dict: A dictionary containing the prediction ('Normal' or 'Pnemonia') 
              and confidence scores.
    
    Raises:
        HTTPException: If the model is not found or image processing fails.
    """
    if model_type not in models:
        # Fallback for potential legacy naming conventions
        if model_type == 'resnet' or model_type == 'resnet_rnn': 
            model_key = 'resnet18'
        elif model_type == 'simple' or model_type == 'simple_rnn':
            model_key = 'simple_cnn'
        else:
             raise HTTPException(status_code=400, detail=f"Model {model_type} not supported")
    else:
        model_key = model_type

    selected_model = models.get(model_key)
    if not selected_model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Read Image
    try:
        contents = await file.read()
        # predict_batch handles byte-level reading using PIL internally
        results = predict_batch(selected_model, [contents], device, transform)
        
        if not results or results[0] is None:
             raise HTTPException(status_code=400, detail="Could not process image")
             
        return results[0]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
