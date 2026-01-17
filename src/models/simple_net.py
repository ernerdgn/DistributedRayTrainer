import torch
import torch.nn as nn
import torch.optim as optim
from src.core.interfaces import IModelArchitecture

class SimpleBinaryNet(nn.Module):
    """The actual PyTorch Neural Network."""
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 64)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(64, 2) # Output: 2 classes

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x

class SimpleModelArchitecture(IModelArchitecture):
    """
    The Adapter that makes SimpleBinaryNet compatible with our 
    Distributed Trainer interface.
    """
    def get_model(self) -> nn.Module:
        return SimpleBinaryNet()

    def get_optimizer(self, model: nn.Module) -> optim.Optimizer:
        # SGD is the classic algorithm for distributed training demos
        return optim.SGD(model.parameters(), lr=0.01)

    def get_loss_function(self) -> nn.modules.loss._Loss:
        return nn.CrossEntropyLoss()