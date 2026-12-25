import torch.nn as nn

# Definition of a simple neural network model for MNIST classification
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5),    # [1, 28, 28] -> [16, 24, 24]
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> [16, 12, 12]
            nn.Conv2d(16, 32, kernel_size=5),   # -> [32, 8, 8]
            nn.ReLU(),
            nn.MaxPool2d(2),                    # -> [32, 4, 4]
            nn.Flatten(),                       # -> [512]
            nn.Linear(32 * 4 * 4, 10)
        )

    def forward(self, x):
        return self.network(x)

MODELS = {"mlp": MNISTModel, "cnn": SmallCNN}

def build_model(name):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    return MODELS[name]()