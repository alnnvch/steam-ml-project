# model of the neural network itself
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self, hidden1=32, hidden2=16, relu = True):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(13,hidden1),
            nn.ReLU() if relu else nn.Identity(),
            nn.Linear(hidden1,hidden2),
            nn.ReLU() if relu else nn.Identity(),
            nn.Linear(hidden2,1),
        )
    def forward(self, x):
        return self.layers(x)