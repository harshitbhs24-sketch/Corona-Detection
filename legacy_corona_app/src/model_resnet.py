import torch
import torch.nn as nn
from torchvision import models

class ResNet18(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNet18, self).__init__()
        # Load pretrained model
        # Note: 'pretrained' parameter is deprecated in newer versions favoring 'weights', 
        # but sticking to 'pretrained=True' for broad compatibility or 'weights=ResNet18_Weights.DEFAULT'
        try:
            from torchvision.models import ResNet18_Weights
            self.model = models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        except ImportError:
             self.model = models.resnet18(pretrained=pretrained)
        
        # Modify the first convolutional layer to accept 1 channel (Grayscale) instead of 3
        # We replace the layer but keep the rest of the architecture
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Modify the final fully connected layer to output num_classes
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)
        
    def forward(self, x):
        return self.model(x)
