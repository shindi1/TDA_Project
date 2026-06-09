import torch.nn as nn


class BaseCNN(nn.Module):
    """CNN for image classification. Supports MNIST (in_channels=1, img_size=28)
    and CIFAR-10 (in_channels=3, img_size=32)."""

    def __init__(self, in_channels=3, img_size=32, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        flat = 32 * (img_size // 4) * (img_size // 4)
        self.fc1 = nn.Linear(flat, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)
        self._flat = flat

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, self._flat)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
