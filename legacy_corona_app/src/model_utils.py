

import torch
from torchvision import transforms
from .model import SimpleCNN
from .model_resnet import ResNet18
import os

def get_transforms(image_size=(224, 224)):
    """
    Returns the standard image transformation pipeline used for both training and inference.
    
    Args:
        image_size (tuple): Target size for resizing the image (width, height).
    
    Returns:
        torchvision.transforms.Compose: Composed transforms including resize, tensor conversion, and normalization.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

def load_model(model_type, model_path, device):
    """
    Factory function to load model architecture and weights.

    Args:
        model_type (str): Type of model to load ("ResNet18" or "SimpleCNN").
        model_path (str): Path to the saved state_dict (.pth file).
        device (torch.device): Device to load the model onto (CPU or CUDA).

    Returns:
        torch.nn.Module: The loaded PyTorch model in evaluation mode.
    """
    if model_type == "ResNet18":
        model = ResNet18(num_classes=2, pretrained=False)
    else:
        model = SimpleCNN(num_classes=2)

    if os.path.exists(model_path):
        try:
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
            print(f"Loaded weights from {model_path}")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Using initialized weights (Warning)")
    else:
        print(f"Warning: Model path {model_path} not found. Using initialized weights.")

    model.to(device)
    model.eval()
    return model
