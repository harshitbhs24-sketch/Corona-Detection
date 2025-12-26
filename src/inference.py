
import torch
from PIL import Image
import io

def predict_batch(model, image_bytes_list, device, transform):
    """
    Predicts class labels for a batch of image bytes.

    This function handles the end-to-end inference pipeline for a batch of images:
    1. Loads images from raw bytes.
    2. Converts to grayscale (mode 'L').
    3. Applies standard transformations (Resize, Normalize).
    4. Runs inference using the provided PyTorch model.
    5. Returns formatted results with confidence scores.

    Args:
        model (torch.nn.Module): The trained PyTorch model.
        image_bytes_list (list): List of image content in bytes.
        device (torch.device): Computation device (CPU or GPU).
        transform (callable): Transformation pipeline to apply.

    Returns:
        list: A list of result dictionaries. Each dictionary contains:
              - 'prediction': 'Normal' or 'Pnemonia'
              - 'conf_normal': Confidence score for the Normal class (0-1).
              - 'conf_pneumonia': Confidence score for the Pnemonia class (0-1).
              Returns 'None' for indices where processing failed.
    """
    valid_images = []
    indices = []
    
    # Preprocess
    for i, img_bytes in enumerate(image_bytes_list):
        try:
            img = Image.open(io.BytesIO(img_bytes)).convert('L')
            tensor = transform(img)
            valid_images.append(tensor)
            indices.append(i)
        except Exception:
            pass # Skip corrupted images

    if not valid_images:
        return [None] * len(image_bytes_list)

    # Stack
    batch_tensor = torch.stack(valid_images).to(device)

    # Inference
    results_map = {}
    try:
        with torch.no_grad():
            outputs = model(batch_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            
            for idx, prob in zip(indices, probs):
                pred_idx = torch.argmax(prob).item()
                label = 'Pnemonia' if pred_idx == 1 else 'Normal'
                results_map[idx] = {
                    'prediction': label,
                    'conf_normal': round(prob[0].item(), 4),
                    'conf_pneumonia': round(prob[1].item(), 4)
                }
    except Exception as e:
        print(f"Batch Inference Failed: {e}")
        return [None] * len(image_bytes_list)

    # Reconstruct original order
    final_output = []
    for i in range(len(image_bytes_list)):
        final_output.append(results_map.get(i))
        
    return final_output
