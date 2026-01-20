"""
Training Script for MNIST Digit Classifier

This script handles the complete training pipeline including:
- Data loading and preprocessing
- Model initialization
- Training loop with validation
- Model checkpointing (saving best model)
- Performance metrics and logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import os
from pathlib import Path

from model import MNISTNet


def get_data_loaders(batch_size=64, data_dir='./data'):
    """
    Create training and validation data loaders for MNIST dataset.

    Args:
        batch_size (int): Number of samples per batch
        data_dir (str): Directory to store/load the dataset

    Returns:
        tuple: (train_loader, val_loader) DataLoader objects
    """
    # Define data transformations
    # Convert to tensor and normalize to mean=0.1307, std=0.3081 (MNIST statistics)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download and load training dataset
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    # Download and load validation dataset
    val_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle training data
        num_workers=2,  # Parallel data loading
        pin_memory=True  # Faster data transfer to GPU
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # No need to shuffle validation data
        num_workers=2,
        pin_memory=True
    )

    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    Train the model for one epoch.

    Args:
        model (nn.Module): The neural network model
        train_loader (DataLoader): Training data loader
        criterion (nn.Module): Loss function
        optimizer (optim.Optimizer): Optimization algorithm
        device (torch.device): Device to run training on (CPU/GPU)
        epoch (int): Current epoch number

    Returns:
        tuple: (average_loss, accuracy) for the epoch
    """
    model.train()  # Set model to training mode

    running_loss = 0.0
    correct = 0
    total = 0

    # Progress tracking
    batch_count = len(train_loader)
    print_interval = max(1, batch_count // 10)  # Print 10 times per epoch

    for batch_idx, (data, target) in enumerate(train_loader):
        # Move data to device
        data, target = data.to(device), target.to(device)

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass
        output = model(data)

        # Calculate loss
        loss = criterion(output, target)

        # Backward pass
        loss.backward()

        # Update weights
        optimizer.step()

        # Track statistics
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        # Print progress
        if (batch_idx + 1) % print_interval == 0 or (batch_idx + 1) == batch_count:
            current_loss = running_loss / (batch_idx + 1)
            current_acc = 100. * correct / total
            print(f'  Batch [{batch_idx + 1}/{batch_count}] | '
                  f'Loss: {current_loss:.4f} | '
                  f'Acc: {current_acc:.2f}%')

    # Calculate epoch statistics
    epoch_loss = running_loss / batch_count
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """
    Evaluate the model on validation data.

    Args:
        model (nn.Module): The neural network model
        val_loader (DataLoader): Validation data loader
        criterion (nn.Module): Loss function
        device (torch.device): Device to run validation on (CPU/GPU)

    Returns:
        tuple: (average_loss, accuracy) for validation set
    """
    model.eval()  # Set model to evaluation mode

    running_loss = 0.0
    correct = 0
    total = 0

    # No gradient computation during validation
    with torch.no_grad():
        for data, target in val_loader:
            # Move data to device
            data, target = data.to(device), target.to(device)

            # Forward pass
            output = model(data)

            # Calculate loss
            loss = criterion(output, target)

            # Track statistics
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    # Calculate validation statistics
    val_loss = running_loss / len(val_loader)
    val_acc = 100. * correct / total

    return val_loss, val_acc


def save_checkpoint(model, optimizer, epoch, val_loss, val_acc, filepath):
    """
    Save model checkpoint.

    Args:
        model (nn.Module): The model to save
        optimizer (optim.Optimizer): The optimizer state
        epoch (int): Current epoch number
        val_loss (float): Validation loss
        val_acc (float): Validation accuracy
        filepath (str): Path to save the checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'val_acc': val_acc
    }
    torch.save(checkpoint, filepath)


def train_model(epochs=15, batch_size=64, learning_rate=0.001, device=None):
    """
    Main training function.

    Args:
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        learning_rate (float): Learning rate for optimizer
        device (torch.device): Device to train on (None for auto-detection)

    Returns:
        nn.Module: Trained model
    """
    # Set device (GPU if available, else CPU)
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 70)
    print("MNIST Digit Classifier - Training")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Learning Rate: {learning_rate}")
    print("=" * 70)

    # Create data loaders
    print("\nLoading MNIST dataset...")
    train_loader, val_loader = get_data_loaders(batch_size=batch_size)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")

    # Initialize model
    print("\nInitializing model...")
    model = MNISTNet().to(device)
    print(f"Total parameters: {model.count_parameters():,}")

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training tracking variables
    best_val_acc = 0.0
    best_epoch = 0
    model_save_path = Path(__file__).parent / 'model.pth'

    print("\n" + "=" * 70)
    print("Starting Training")
    print("=" * 70)

    # Training loop
    for epoch in range(1, epochs + 1):
        epoch_start_time = time.time()

        print(f"\nEpoch {epoch}/{epochs}")
        print("-" * 70)

        # Train for one epoch
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # Validate
        print("  Validating...")
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        # Calculate epoch time
        epoch_time = time.time() - epoch_start_time

        # Print epoch summary
        print("-" * 70)
        print(f"Epoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        print(f"  Time: {epoch_time:.2f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(
                model, optimizer, epoch, val_loss, val_acc, model_save_path
            )
            print(f"  New best model saved! (Val Acc: {val_acc:.2f}%)")

        print("=" * 70)

    # Training complete
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Best validation accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print(f"Model saved to: {model_save_path}")
    print("=" * 70)

    return model


def load_model(checkpoint_path, device=None):
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path (str): Path to the checkpoint file
        device (torch.device): Device to load model on

    Returns:
        nn.Module: Loaded model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Initialize model
    model = MNISTNet().to(device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Model loaded from epoch {checkpoint['epoch']}")
    print(f"Validation accuracy: {checkpoint['val_acc']:.2f}%")

    return model


if __name__ == "__main__":
    # Train the model with default hyperparameters
    trained_model = train_model(
        epochs=15,
        batch_size=64,
        learning_rate=0.001
    )
