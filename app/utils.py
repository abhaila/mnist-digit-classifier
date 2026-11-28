"""
Utility functions for image preprocessing and prediction handling.

This module provides functions for:
- Preprocessing canvas images to match the training pipeline
- Image centering and normalization
- Canvas state validation
- Prediction probability extraction
"""

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy import ndimage

from config import CANVAS_SIZE, MODEL_INPUT_SIZE, MNIST_MEAN, MNIST_STD


def is_canvas_empty(image_data):
    """
    Check if the canvas is empty (all black pixels).

    Args:
        image_data (dict): Canvas image data from streamlit_drawable_canvas

    Returns:
        bool: True if canvas is empty, False otherwise
    """
    if image_data is None or image_data.image_data is None:
        return True

    # Check if all pixels are black (0,0,0) or transparent
    img_array = image_data.image_data

    # Check RGB channels (ignore alpha if present)
    if len(img_array.shape) == 3:
        # Sum across RGB channels - empty canvas will be all zeros
        rgb_sum = np.sum(img_array[:, :, :3])
        return rgb_sum == 0

    return True


def center_image(image_array):
    """
    Center the digit in the image using center of mass calculation.

    This function replicates MNIST preprocessing by:
    1. Computing the center of mass of the drawn pixels
    2. Shifting the image so the center of mass is at the image center

    Args:
        image_array (np.ndarray): Grayscale image array (28x28)

    Returns:
        np.ndarray: Centered image array (28x28)
    """
    # Calculate center of mass
    cy, cx = ndimage.center_of_mass(image_array)

    # If center of mass calculation fails (empty image), return original
    if np.isnan(cy) or np.isnan(cx):
        return image_array

    # Calculate shift needed to center the digit
    rows, cols = image_array.shape
    shiftx = int(np.round(cols / 2.0 - cx))
    shifty = int(np.round(rows / 2.0 - cy))

    # Shift the image
    centered = ndimage.shift(image_array, [shifty, shiftx], cval=0)

    return centered


def preprocess_canvas_image(image_data):
    """
    Preprocess canvas image to match MNIST training pipeline exactly.

    This function performs the following steps:
    1. Extract RGB data from canvas (ignore alpha channel)
    2. Convert to grayscale
    3. Invert colors (canvas is white on black, MNIST is black on white)
    4. Resize from canvas size (280x280) to model input size (28x28)
    5. Center the digit using center of mass
    6. Normalize pixel values to [0, 1]
    7. Apply MNIST normalization (mean=0.1307, std=0.3081)
    8. Convert to PyTorch tensor with correct shape (1, 1, 28, 28)

    Args:
        image_data (dict): Canvas image data from streamlit_drawable_canvas

    Returns:
        torch.Tensor: Preprocessed image tensor of shape (1, 1, 28, 28)
    """
    # Extract image array from canvas data
    img_array = image_data.image_data

    # Convert to PIL Image (RGB only, ignore alpha channel)
    # Canvas stores data as RGBA, we only need RGB
    img = Image.fromarray(img_array[:, :, :3].astype('uint8'), 'RGB')

    # Convert to grayscale
    img = img.convert('L')

    # Invert image (canvas is white on black, MNIST is black on white)
    img = ImageOps.invert(img)

    # Resize to model input size using high-quality antialiasing
    # This matches the MNIST dataset preprocessing
    img = img.resize((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.LANCZOS)

    # Convert to numpy array
    img_array = np.array(img, dtype=np.float32)

    # Center the digit using center of mass (MNIST preprocessing step)
    img_array = center_image(img_array)

    # Normalize pixel values to [0, 1] range
    img_array = img_array / 255.0

    # Apply MNIST normalization (same as training pipeline)
    # normalize = (x - mean) / std
    img_array = (img_array - MNIST_MEAN) / MNIST_STD

    # Convert to PyTorch tensor
    img_tensor = torch.from_numpy(img_array).float()

    # Add batch and channel dimensions: (28, 28) -> (1, 1, 28, 28)
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)

    return img_tensor


def get_prediction_probabilities(model, image_tensor):
    """
    Get prediction probabilities for all digit classes.

    Args:
        model (nn.Module): Trained MNIST model
        image_tensor (torch.Tensor): Preprocessed image tensor (1, 1, 28, 28)

    Returns:
        dict: Dictionary mapping digit (0-9) to probability (0-1)
              Example: {0: 0.01, 1: 0.95, 2: 0.02, ..., 9: 0.01}
    """
    # Set model to evaluation mode (disables dropout, batch norm in eval mode)
    model.eval()

    # Disable gradient computation for inference (faster, less memory)
    with torch.no_grad():
        # Forward pass through the model
        output = model(image_tensor)

        # Apply softmax to get probabilities (model outputs logits)
        probabilities = torch.nn.functional.softmax(output, dim=1)

        # Convert to numpy array and flatten
        probs = probabilities.squeeze().numpy()

    # Create dictionary mapping digit to probability
    prediction_dict = {digit: float(prob) for digit, prob in enumerate(probs)}

    return prediction_dict
