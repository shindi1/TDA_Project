import torch.nn as nn

# TODO: implement CNN for image classification experiments


class BaseCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        raise NotImplementedError("BaseCNN not yet implemented")

    def forward(self, x):
        raise NotImplementedError
