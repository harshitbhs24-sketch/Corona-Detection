"""Neural models: MLP, SimpleCNN (from the original project), ResNet-18 transfer learning."""
import torch.nn as nn
from torchvision import models


class MLP(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=(256, 64)):
        super().__init__()
        layers, d = [nn.Flatten()], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.3)]; d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


class SimpleCNN(nn.Module):
    """Same idea as the original project's SimpleCNN, made size-independent."""
    def __init__(self, n_classes, in_ch=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3),
                                        nn.Linear(128 * 16, 128), nn.ReLU(), nn.Linear(128, n_classes))

    def forward(self, x): return self.classifier(self.features(x))


def resnet18(n_classes, pretrained=True):
    try:
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=w)
    except Exception:           # no internet to fetch weights -> random init (reported in results)
        m = models.resnet18(weights=None); pretrained = False
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    m.pretrained_loaded = pretrained
    return m


def build(name, n_classes, size):
    if name == "mlp": return MLP(3 * size * size, n_classes)
    if name == "simple_cnn": return SimpleCNN(n_classes)
    if name == "resnet18": return resnet18(n_classes)
    raise ValueError(name)
