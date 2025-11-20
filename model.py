from torchvision.models.resnet import resnet18
import torch.nn as nn
import torch

class Resnet18(nn.Module):
    def __init__(self, num_classes: int=2, weight_path=None):
        super().__init__()
        self.model = resnet18(weights=None)
        if weight_path is not None:
            state_dict = torch.load(weight_path, map_location="cpu")
            self.model.load_state_dict(state_dict)
        self.model.fc = nn.Sequential(
            nn.Linear(self.model.fc.in_features, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)