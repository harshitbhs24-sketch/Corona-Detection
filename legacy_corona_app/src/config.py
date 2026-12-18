
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# GCP Configuration
GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "gen-lang-client-0838827494")
BUCKET_NAME = os.getenv("BUCKET_NAME", "gcs-public-data--healthcare-nih-chest-xray")
PREFIX = "png/"

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Inference Configuration
TARGET_COUNT = 100000 
BATCH_SIZE = 128        
DOWNLOAD_THREADS = 16   
BATCH_SAVE = 5000       
OUTPUT_FILE = "gcp_nih_full_prediction.csv"

# Model Configuration
MODEL_TYPE = "SimpleCNN" 
MODEL_PATH = os.getenv("MODEL_PATH_SIMPLE", "models/simple_cnn_new.pth")
RESNET_PATH = os.getenv("MODEL_PATH_RESNET", "models/resnet18_best.pth")
IMAGE_SIZE = (224, 224)
IMAGE_SIZE = (224, 224)
