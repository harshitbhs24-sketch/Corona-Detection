import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import os

class XRayDataset(Dataset):
    def __init__(self, metadata_df, base_image_dir, transform=None):
        """
        Args:
            metadata_df (pd.DataFrame): DataFrame containing metadata with 'X_ray_image_name' and 'Label'.
            base_image_dir (str): Root directory where images are stored (containing train/ and test/ folders).
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.metadata = metadata_df
        self.base_dir = base_image_dir
        self.transform = transform
        
        # Encoding: Normal -> 0, Pnemonia -> 1 (as established in original notebook)
        self.label_map = {'Normal': 0, 'Pnemonia': 1}

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        img_name = row['X_ray_image_name']
        dataset_type = row['Dataset_type'] # TRAIN or TEST
        label_str = row['Label']
        
        # Determine path based on dataset type
        # Assuming structure: base_dir/train/ and base_dir/test/
        sub_dir = 'train' if dataset_type == 'TRAIN' else 'test'
        img_path = os.path.join(self.base_dir, sub_dir, img_name)
        
        # Open Image
        try:
            image = Image.open(img_path).convert('L') # Convert to grayscale
        except (FileNotFoundError, OSError):
             # Handle missing files gracefully-ish (or fail loudly if safer)
             # For now, let's skip/error, but in a real app might return None or placeholder
             raise FileNotFoundError(f"Image not found at {img_path}")

        if self.transform:
            image = self.transform(image)
            
        label = self.label_map.get(label_str, 0) # Default to Normal if unknown
        
        # Return as LongTensor for label (CrossEntropyLoss expects Long)
        return image, torch.tensor(label, dtype=torch.long)

def get_transforms():
    """Returns a dictionary of transforms for 'train' and 'test'."""
    return {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  
        ]),
        'test': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]) 
        ])
    }
