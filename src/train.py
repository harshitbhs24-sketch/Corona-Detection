import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import os
import argparse
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

import time
try:
    import psutil
except ImportError:
    psutil = None
# Local imports
from model import SimpleCNN
from dataset import XRayDataset, get_transforms

def train_model(args):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Data
    print(f"Loading metadata from {args.metadata}")
    metadata = pd.read_csv(args.metadata)
    
    # Split into train and test
    train_df = metadata[metadata['Dataset_type'] == 'TRAIN']
    test_df = metadata[metadata['Dataset_type'] == 'TEST']
    
    transforms = get_transforms()
    
    train_dataset = XRayDataset(train_df, args.data_dir, transform=transforms['train'])
    test_dataset = XRayDataset(test_df, args.data_dir, transform=transforms['test'])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Training Info: {len(train_dataset)} training images, {len(test_dataset)} test images.")

    # 2. Initialize Model, Loss, Optimizer
    model = SimpleCNN(num_classes=2).to(device)
    # Calculate Class Weights to handle imbalance
    train_counts = train_df['Label'].value_counts()
    normal_count = train_counts.get('Normal', 0)
    pneumonia_count = train_counts.get('Pnemonia', 0)
    
    print(f"Class Balance: Normal={normal_count}, Pneumonia={pneumonia_count}")
    

    # weight class addition
    # Weight = Total / (2 * Count) - standard formula
    total_count = normal_count + pneumonia_count
    weight_normal = total_count / (2 * normal_count) if normal_count > 0 else 1.0
    weight_pneumonia = total_count / (2 * pneumonia_count) if pneumonia_count > 0 else 1.0
    
    class_weights = torch.tensor([weight_normal, weight_pneumonia]).float().to(device)
    print(f"Using Class Weights: Normal={weight_normal:.2f}, Pneumonia={weight_pneumonia:.2f}")

    # 2. Initialize Model, Loss, Optimizer
    model = SimpleCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # 3. Training Loop
    print("Starting training...")
    print("Starting training...")
    best_accuracy = 0.0
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            total += labels.size(0)
            correct += (predicted.view(-1) == labels.view(-1)).sum().item()
            
            # Real-time batch logging
            if (i + 1) % 10 == 0:
                 batch_cpu = psutil.cpu_percent() if psutil else 0
                 batch_ram = psutil.virtual_memory().percent if psutil else 0
                 print(f"Epoch [{epoch+1}/{args.epochs}] Step [{i+1}/{len(train_loader)}] | Loss: {loss.item():.4f} | CPU: {batch_cpu}% | RAM: {batch_ram}%")
            
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total
        epoch_time = time.time() - epoch_start
        
        # Resource Usage
        resource_info = ""
        if psutil:
            cpu_percent = psutil.cpu_percent()
            mem = psutil.virtual_memory()
            resource_info = f" | CPU: {cpu_percent}% | RAM: {mem.percent}%"
            
        print(f"Epoch [{epoch+1}/{args.epochs}] | Time: {epoch_time:.2f}s{resource_info}")
        print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}%")
        
        # Validate/Evaluate every epoch
        val_acc = evaluate(model, test_loader, device)
        
        # Save Best Model
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(model.state_dict(), args.save_path)
            print(f"Model saved to {args.save_path} (Accuracy: {best_accuracy:.2f}%)")
            
def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Print report
    # Print report
    target_names = ['Normal', 'Pnemonia']
    print("\n" + "="*40)
    print("       PERFORMANCE MATRICES")
    print("="*40)
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    
    print("Confusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    acc = 100 * accuracy_score(all_labels, all_preds)
    print(cm)
    print("="*40 + "\n")
    
    # Save Confusion Matrix Plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    cm_path = os.path.join(project_root, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Confusion Matrix image saved to {cm_path}")
    
    # Generate MD Report
    report_content = f"""# Corona Detection Training Report
**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}

## Performance Metrics
**Best Accuracy:** {acc:.2f}%

**Classification Report:**
```
{classification_report(all_labels, all_preds, target_names=target_names)}
```

**Confusion Matrix:**
```
{cm}
```

![Confusion Matrix](./confusion_matrix.png)
"""
    report_path = os.path.join(project_root, "training_report.md")
    with open(report_path, "w") as f:
        f.write(report_content)
    print(f"Training report saved to {report_path}")
    
    return acc

if __name__ == "__main__":
    # Get the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    # Define absolute default paths
    default_metadata = os.path.join(project_root, "data", "metadata.csv")
    default_data_dir = os.path.join(project_root, "data", "Coronahack-Chest-XRay-Dataset", "Coronahack-Chest-XRay-Dataset")
    default_save_path = os.path.join(project_root, "models", "simple_cnn_new.pth")

    parser = argparse.ArgumentParser(description='Train Corona Detection CNN')
    
    parser.add_argument('--metadata', type=str, default=default_metadata, help='Path to metadata CSV')
    parser.add_argument('--data_dir', type=str, default=default_data_dir, help='Root directory of images')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--save_path', type=str, default=default_save_path, help='Path to save trained model')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.metadata):
        print(f"Error: Metadata file not found at {args.metadata}")
    else:
        # We assume data_dir might not exist if user hasn't downloaded dataset, 
        # but we allow script to start if validation passes
        train_model(args)
