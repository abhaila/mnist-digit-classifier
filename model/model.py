"""
MNISTNet: Convolutional Neural Network for MNIST Digit Classification

This module implements a 3-layer CNN architecture with batch normalization,
dropout, and max pooling for robust digit recognition.

Architecture:
    - Conv1: 1->32 channels, 3x3 kernel, BatchNorm, ReLU, MaxPool
    - Conv2: 32->64 channels, 3x3 kernel, BatchNorm, ReLU, MaxPool, Dropout
    - Conv3: 64->128 channels, 3x3 kernel, BatchNorm, ReLU, Dropout
    - Fully Connected: 128 * 3 * 3 -> 128 -> 10 (output classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTNet(nn.Module):
    """
    3-Layer Convolutional Neural Network for MNIST digit classification.

    The network processes 28x28 grayscale images through three convolutional
    layers with increasing filter depths (32, 64, 128), followed by fully
    connected layers for classification into 10 digit classes.

    Features:
        - Batch normalization for training stability
        - Dropout for regularization (prevents overfitting)
        - Max pooling for spatial dimension reduction
        - ReLU activation for non-linearity
    """

    def __init__(self):
        """
        Initialize the MNISTNet architecture.

        Layer dimensions:
            Input: (batch, 1, 28, 28)
            After Conv1+Pool: (batch, 32, 13, 13)
            After Conv2+Pool: (batch, 64, 5, 5)
            After Conv3: (batch, 128, 3, 3)
            After Flatten: (batch, 1152)
            After FC1: (batch, 128)
            Output: (batch, 10)
        """
        super(MNISTNet, self).__init__()

        # First convolutional block: 1 -> 32 channels
        # Input: 28x28, Output after conv: 26x26, Output after pool: 13x13
        self.conv1 = nn.Conv2d(
            in_channels=1,      # Grayscale input
            out_channels=32,    # 32 feature maps
            kernel_size=3,      # 3x3 filters
            stride=1,
            padding=0           # No padding (reduces from 28 to 26)
        )
        self.bn1 = nn.BatchNorm2d(32)  # Normalize 32 feature maps
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 26->13

        # Second convolutional block: 32 -> 64 channels
        # Input: 13x13, Output after conv: 11x11, Output after pool: 5x5
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,    # 64 feature maps
            kernel_size=3,
            stride=1,
            padding=0           # No padding (reduces from 13 to 11)
        )
        self.bn2 = nn.BatchNorm2d(64)  # Normalize 64 feature maps
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 11->5
        self.dropout1 = nn.Dropout(p=0.25)  # Drop 25% of neurons

        # Third convolutional block: 64 -> 128 channels
        # Input: 5x5, Output after conv: 3x3
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,   # 128 feature maps
            kernel_size=3,
            stride=1,
            padding=0           # No padding (reduces from 5 to 3)
        )
        self.bn3 = nn.BatchNorm2d(128)  # Normalize 128 feature maps
        self.dropout2 = nn.Dropout(p=0.25)  # Drop 25% of neurons

        # Fully connected layers
        # Flatten: 128 * 3 * 3 = 1152 features
        self.fc1 = nn.Linear(128 * 3 * 3, 128)  # Hidden layer with 128 units
        self.dropout3 = nn.Dropout(p=0.5)  # Drop 50% for FC layer
        self.fc2 = nn.Linear(128, 10)  # Output layer (10 digit classes)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, 28, 28)

        Returns:
            torch.Tensor: Output logits of shape (batch_size, 10)
        """
        # First convolutional block
        # (batch, 1, 28, 28) -> (batch, 32, 26, 26)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        # (batch, 32, 26, 26) -> (batch, 32, 13, 13)
        x = self.pool1(x)

        # Second convolutional block
        # (batch, 32, 13, 13) -> (batch, 64, 11, 11)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        # (batch, 64, 11, 11) -> (batch, 64, 5, 5)
        x = self.pool2(x)
        x = self.dropout1(x)

        # Third convolutional block
        # (batch, 64, 5, 5) -> (batch, 128, 3, 3)
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout2(x)

        # Flatten for fully connected layers
        # (batch, 128, 3, 3) -> (batch, 1152)
        x = x.view(x.size(0), -1)

        # Fully connected layers
        # (batch, 1152) -> (batch, 128)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout3(x)

        # Output layer
        # (batch, 128) -> (batch, 10)
        x = self.fc2(x)

        return x

    def count_parameters(self):
        """
        Count the total number of trainable parameters in the model.

        Returns:
            int: Total number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_model_summary(model, input_size=(1, 1, 28, 28)):
    """
    Print a summary of the model architecture.

    Args:
        model (nn.Module): The model to summarize
        input_size (tuple): Input tensor size (batch, channels, height, width)
    """
    print("=" * 70)
    print("MNISTNet Architecture Summary")
    print("=" * 70)
    print(f"Total trainable parameters: {model.count_parameters():,}")
    print("=" * 70)
    print("\nLayer Details:")
    print("-" * 70)

    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name:30s} | Shape: {str(list(param.shape)):20s} | "
                  f"Parameters: {param.numel():,}")

    print("=" * 70)


if __name__ == "__main__":
    # Test the model architecture
    model = MNISTNet()

    # Print model summary
    get_model_summary(model)

    # Test forward pass with dummy input
    print("\nTesting forward pass...")
    dummy_input = torch.randn(4, 1, 28, 28)  # Batch of 4 images
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output logits sample:\n{output[0]}")

    print("\nModel initialized successfully!")
