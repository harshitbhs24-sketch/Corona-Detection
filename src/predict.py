import torch
from torchvision import transforms
from PIL import Image
import sys
import os
import argparse

# Local imports
from model import SimpleCNN
# We can mistakenly assume dataset.py handles single image transforms, 
# but it's often cleaner to redefine or import 'get_transforms' locally if we want consistency.
# I'll import get_transforms from dataset.
from dataset import get_transforms

def predict_single_image(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Model
    model = SimpleCNN(num_classes=2)
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model file '{args.model_path}' not found.")
        return

    try:
        state_dict = torch.load(args.model_path, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Failed to load weights: {e}")
        # Try full model load fallback
        try:
             model = torch.load(args.model_path, map_location=device)
        except:
            print("Could not load model file.")
            return
            
    model.to(device)
    model.eval()

    # Process Image
    # transform = get_transforms()['test'] # Use the same transform as test set
    # Actually, for single image we need to handle PIL open inside the loop or here
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]) 
    ])

    if not os.path.exists(args.image_path):
        print(f"Error: Image '{args.image_path}' not found.")
        return

    image = Image.open(args.image_path).convert('L')
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        prediction_idx = torch.argmax(probabilities).item()

    classes = {0: 'Normal', 1: 'Pnemonia'}
    result = classes.get(prediction_idx, "Unknown")
    
    print("-" * 30)
    print(f"Image: {os.path.basename(args.image_path)}")
    print(f"Prediction: {result.upper()}")
    print(f"Confidence: {probabilities[prediction_idx].item() * 100:.2f}%")
    print(f"Probabilities: Normal: {probabilities[0]:.4f} | Pnemonia: {probabilities[1]:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict Corona/Pneumonia from X-Ray')
    parser.add_argument('image_path', type=str, help='Path to image file')
    
    # Get the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up one level to project root
    project_root = os.path.dirname(script_dir)
    
    default_model_path = os.path.join(project_root, "models", "simple_cnn_new.pth")
    parser.add_argument('--model_path', type=str, default=default_model_path, help='Path to model weights')
    
    args = parser.parse_args()
    predict_single_image(args)
