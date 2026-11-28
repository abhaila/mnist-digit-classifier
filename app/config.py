"""
Configuration constants for the MNIST Digit Classifier Web Application.

This module centralizes all configuration values including canvas settings,
model parameters, preprocessing constants, and UI settings.
"""

# Canvas Configuration
CANVAS_SIZE = 280  # Display size for the drawing canvas (280x280 pixels)
MODEL_INPUT_SIZE = 28  # Model expects 28x28 pixel images
STROKE_WIDTH = 20  # Width of the drawing stroke in pixels
STROKE_COLOR = "#FFFFFF"  # White color for drawing (hex format)
BACKGROUND_COLOR = "#000000"  # Black background (hex format)
DRAWING_MODE = "freedraw"  # Canvas drawing mode

# MNIST Normalization Constants (must match training pipeline)
MNIST_MEAN = 0.1307  # Mean value for MNIST dataset normalization
MNIST_STD = 0.3081  # Standard deviation for MNIST dataset normalization

# Model Configuration
MODEL_PATH = "../model/model.pth"  # Relative path to the trained model
DEVICE = "cpu"  # Device for inference (CPU for web app compatibility)

# Prediction Display Configuration
CONFIDENCE_THRESHOLD = 0.1  # Minimum confidence to display (10%)
TOP_K_PREDICTIONS = 3  # Number of top predictions to highlight

# Session State Keys
SESSION_HISTORY_KEY = "prediction_history"  # Key for storing prediction history
SESSION_FEEDBACK_KEY = "feedback_data"  # Key for storing feedback data

# UI Text Constants
APP_TITLE = "MNIST Digit Classifier"
APP_DESCRIPTION = """
Draw a digit (0-9) on the canvas below and see the model's prediction in real-time.
The model uses a convolutional neural network trained on the MNIST dataset.
"""
CANVAS_INSTRUCTION = "Draw a digit (0-9) on the canvas:"
PREDICTION_HEADER = "Prediction Results"
HISTORY_HEADER = "Prediction History"
FEEDBACK_HEADER = "Feedback"
CLEAR_BUTTON_TEXT = "Clear Canvas"

# Feedback Options
FEEDBACK_OPTIONS = [
    "Select feedback...",
    "Correct prediction",
    "Wrong prediction",
    "Unclear drawing",
    "Model uncertain",
    "Other"
]

# History Configuration
MAX_HISTORY_ITEMS = 10  # Maximum number of history items to keep
HISTORY_IMAGE_SIZE = 56  # Size to display history images (2x model size for clarity)

# Error Messages
ERROR_MODEL_LOAD = "Error loading model. Please ensure the model file exists at: {}"
ERROR_PREDICTION = "Error during prediction. Please try redrawing the digit."
ERROR_EMPTY_CANVAS = "Canvas is empty. Please draw a digit first."

# Info Messages
INFO_CANVAS_EMPTY = "Draw a digit to see predictions"
INFO_PREDICTION_READY = "Model ready for predictions"
