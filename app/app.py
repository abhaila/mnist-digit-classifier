"""
MNIST Digit Classifier - Streamlit Web Application

This application provides an interactive interface for digit recognition using
a trained CNN model. Users can draw digits on a canvas and receive real-time
predictions with confidence scores.

Features:
- Interactive drawing canvas (280x280 display, scaled to 28x28 for model)
- Real-time predictions (automatic, no button needed)
- Confidence visualization with bar charts
- Prediction history tracking
- User feedback system
- Error handling and validation
"""

import streamlit as st
import torch
import numpy as np
from pathlib import Path
import sys
from datetime import datetime
from streamlit_drawable_canvas import st_canvas
import plotly.graph_objects as go

# Add parent directory to path to import model module
sys.path.append(str(Path(__file__).parent.parent))
from model.model import MNISTNet

# Import local modules
from config import (
    CANVAS_SIZE, STROKE_WIDTH, STROKE_COLOR, BACKGROUND_COLOR, DRAWING_MODE,
    MODEL_PATH, DEVICE, CONFIDENCE_THRESHOLD, TOP_K_PREDICTIONS,
    SESSION_HISTORY_KEY, SESSION_FEEDBACK_KEY,
    APP_TITLE, APP_DESCRIPTION, CANVAS_INSTRUCTION, PREDICTION_HEADER,
    HISTORY_HEADER, FEEDBACK_HEADER, CLEAR_BUTTON_TEXT,
    FEEDBACK_OPTIONS, MAX_HISTORY_ITEMS, HISTORY_IMAGE_SIZE,
    ERROR_MODEL_LOAD, ERROR_PREDICTION, ERROR_EMPTY_CANVAS, INFO_CANVAS_EMPTY
)
from utils import (
    preprocess_canvas_image, is_canvas_empty, get_prediction_probabilities
)


@st.cache_resource
def load_model():
    """
    Load the trained MNIST model from checkpoint.

    Uses @st.cache_resource to load the model only once and cache it
    across all user sessions for better performance.

    Returns:
        nn.Module: Loaded model in evaluation mode, or None if loading fails

    Raises:
        Displays Streamlit error message if model loading fails
    """
    try:
        # Construct absolute path to model file
        model_path = Path(__file__).parent / MODEL_PATH
        model_path = model_path.resolve()

        # Check if model file exists
        if not model_path.exists():
            st.error(ERROR_MODEL_LOAD.format(model_path))
            return None

        # Initialize model architecture
        model = MNISTNet()

        # Load model weights from checkpoint
        checkpoint = torch.load(model_path, map_location=torch.device(DEVICE))
        model.load_state_dict(checkpoint['model_state_dict'])

        # Set to evaluation mode (important for inference)
        model.eval()

        # Display model info in sidebar
        with st.sidebar:
            st.success(f"Model loaded successfully!")
            st.info(f"Validation Accuracy: {checkpoint['val_acc']:.2f}%")
            st.info(f"Epoch: {checkpoint['epoch']}")

        return model

    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


def initialize_session_state():
    """
    Initialize Streamlit session state variables.

    Session state persists across reruns and allows us to store:
    - Prediction history
    - User feedback data
    """
    if SESSION_HISTORY_KEY not in st.session_state:
        st.session_state[SESSION_HISTORY_KEY] = []

    if SESSION_FEEDBACK_KEY not in st.session_state:
        st.session_state[SESSION_FEEDBACK_KEY] = []


def create_confidence_chart(predictions):
    """
    Create an interactive bar chart showing prediction probabilities.

    Args:
        predictions (dict): Dictionary mapping digits (0-9) to probabilities

    Returns:
        plotly.graph_objects.Figure: Interactive bar chart
    """
    # Sort predictions by digit (0-9)
    digits = sorted(predictions.keys())
    probabilities = [predictions[d] * 100 for d in digits]  # Convert to percentages

    # Determine which bars to highlight (top predictions)
    sorted_probs = sorted(enumerate(probabilities), key=lambda x: x[1], reverse=True)
    top_indices = [idx for idx, _ in sorted_probs[:TOP_K_PREDICTIONS]]

    # Create colors: highlight top predictions
    colors = ['#FF6B6B' if i in top_indices else '#4ECDC4' for i in range(len(digits))]

    # Create bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=[str(d) for d in digits],
            y=probabilities,
            marker_color=colors,
            text=[f'{p:.1f}%' for p in probabilities],
            textposition='outside',
            hovertemplate='Digit %{x}<br>Confidence: %{y:.2f}%<extra></extra>'
        )
    ])

    # Update layout
    fig.update_layout(
        title="Confidence Distribution",
        xaxis_title="Digit",
        yaxis_title="Confidence (%)",
        yaxis_range=[0, 105],  # Extra space for text labels
        height=400,
        showlegend=False,
        hovermode='x unified'
    )

    return fig


def display_prediction_results(predictions, predicted_digit):
    """
    Display prediction results with confidence visualization.

    Args:
        predictions (dict): Dictionary mapping digits to probabilities
        predicted_digit (int): The predicted digit (highest probability)
    """
    st.subheader(PREDICTION_HEADER)

    # Display predicted digit prominently
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f"<h1 style='text-align: center; color: #FF6B6B;'>{predicted_digit}</h1>",
                    unsafe_allow_html=True)
        confidence = predictions[predicted_digit] * 100
        st.markdown(f"<p style='text-align: center; font-size: 20px;'>Confidence: {confidence:.2f}%</p>",
                    unsafe_allow_html=True)

    # Display confidence chart
    st.plotly_chart(create_confidence_chart(predictions), use_container_width=True)

    # Display top predictions in a table
    st.markdown("#### Top Predictions:")
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    top_preds = sorted_preds[:TOP_K_PREDICTIONS]

    for rank, (digit, prob) in enumerate(top_preds, 1):
        confidence = prob * 100
        # Only show predictions above threshold
        if confidence >= CONFIDENCE_THRESHOLD * 100:
            col1, col2, col3 = st.columns([1, 3, 1])
            with col1:
                st.write(f"**{rank}.**")
            with col2:
                st.write(f"Digit **{digit}**")
            with col3:
                st.write(f"{confidence:.1f}%")


def add_to_history(image_data, predicted_digit, predictions):
    """
    Add prediction to session history.

    Args:
        image_data: Canvas image data
        predicted_digit (int): Predicted digit
        predictions (dict): All prediction probabilities
    """
    # Extract image array for history display
    img_array = image_data.image_data[:, :, :3]  # RGB only

    history_item = {
        'timestamp': datetime.now().strftime("%H:%M:%S"),
        'predicted_digit': predicted_digit,
        'confidence': predictions[predicted_digit] * 100,
        'image': img_array,
        'all_predictions': predictions.copy()
    }

    # Add to history (most recent first)
    st.session_state[SESSION_HISTORY_KEY].insert(0, history_item)

    # Limit history size
    if len(st.session_state[SESSION_HISTORY_KEY]) > MAX_HISTORY_ITEMS:
        st.session_state[SESSION_HISTORY_KEY] = \
            st.session_state[SESSION_HISTORY_KEY][:MAX_HISTORY_ITEMS]


def display_prediction_history():
    """
    Display prediction history in an expandable section.
    """
    history = st.session_state[SESSION_HISTORY_KEY]

    if not history:
        st.info("No predictions yet. Draw a digit to get started!")
        return

    st.subheader(HISTORY_HEADER)

    with st.expander(f"View History ({len(history)} predictions)", expanded=False):
        for idx, item in enumerate(history):
            col1, col2, col3 = st.columns([1, 3, 1])

            with col1:
                # Display thumbnail of drawn digit
                st.image(item['image'], width=HISTORY_IMAGE_SIZE)

            with col2:
                st.write(f"**Time:** {item['timestamp']}")
                st.write(f"**Predicted:** {item['predicted_digit']}")
                st.write(f"**Confidence:** {item['confidence']:.2f}%")

            with col3:
                # Show mini bar for top 3 predictions
                top_3 = sorted(item['all_predictions'].items(),
                             key=lambda x: x[1], reverse=True)[:3]
                for digit, prob in top_3:
                    st.write(f"{digit}: {prob*100:.1f}%")

            if idx < len(history) - 1:
                st.divider()


def display_feedback_section(predicted_digit):
    """
    Display user feedback section.

    Args:
        predicted_digit (int): Current predicted digit
    """
    st.subheader(FEEDBACK_HEADER)

    col1, col2 = st.columns([3, 1])

    with col1:
        feedback = st.selectbox(
            "How was this prediction?",
            FEEDBACK_OPTIONS,
            key=f"feedback_{len(st.session_state[SESSION_HISTORY_KEY])}"
        )

    with col2:
        if st.button("Submit"):
            if feedback != FEEDBACK_OPTIONS[0]:  # Not default option
                feedback_item = {
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'predicted_digit': predicted_digit,
                    'feedback': feedback
                }
                st.session_state[SESSION_FEEDBACK_KEY].append(feedback_item)
                st.success("Thank you for your feedback!")
            else:
                st.warning("Please select a feedback option.")

    # Show feedback stats in sidebar
    if st.session_state[SESSION_FEEDBACK_KEY]:
        with st.sidebar:
            st.markdown("### Feedback Stats")
            st.info(f"Total feedback: {len(st.session_state[SESSION_FEEDBACK_KEY])}")


def main():
    """
    Main application function.
    """
    # Page configuration
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🔢",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Title and description
    st.title(APP_TITLE)
    st.markdown(APP_DESCRIPTION)

    # Initialize session state
    initialize_session_state()

    # Load model
    model = load_model()

    if model is None:
        st.error("Failed to load model. Please check the error message above.")
        return

    # Sidebar information
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This application uses a Convolutional Neural Network (CNN)
        trained on the MNIST dataset to recognize handwritten digits.

        **How to use:**
        1. Draw a digit (0-9) on the canvas
        2. View the prediction results automatically
        3. Check the confidence distribution
        4. Provide feedback on predictions
        """)

        st.markdown("---")
        st.markdown("**Model Architecture:**")
        st.code(f"Parameters: {model.count_parameters():,}")

    # Main layout: Canvas on left, Results on right
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(f"### {CANVAS_INSTRUCTION}")

        # Create canvas
        canvas_result = st_canvas(
            fill_color=BACKGROUND_COLOR,
            stroke_width=STROKE_WIDTH,
            stroke_color=STROKE_COLOR,
            background_color=BACKGROUND_COLOR,
            height=CANVAS_SIZE,
            width=CANVAS_SIZE,
            drawing_mode=DRAWING_MODE,
            key="canvas"
        )

        # Clear button
        if st.button(CLEAR_BUTTON_TEXT):
            st.rerun()

    with col2:
        # Check if canvas has content
        if canvas_result.image_data is not None:
            if not is_canvas_empty(canvas_result):
                try:
                    # Preprocess image
                    image_tensor = preprocess_canvas_image(canvas_result)

                    # Get predictions
                    predictions = get_prediction_probabilities(model, image_tensor)

                    # Get predicted digit (highest probability)
                    predicted_digit = max(predictions.items(), key=lambda x: x[1])[0]

                    # Display results
                    display_prediction_results(predictions, predicted_digit)

                    # Add to history
                    # Only add if it's a new prediction (check if last history item is different)
                    if (not st.session_state[SESSION_HISTORY_KEY] or
                        st.session_state[SESSION_HISTORY_KEY][0]['predicted_digit'] != predicted_digit):
                        add_to_history(canvas_result, predicted_digit, predictions)

                    # Feedback section
                    st.markdown("---")
                    display_feedback_section(predicted_digit)

                except Exception as e:
                    st.error(f"{ERROR_PREDICTION}\n\nDetails: {str(e)}")
            else:
                st.info(INFO_CANVAS_EMPTY)
        else:
            st.info(INFO_CANVAS_EMPTY)

    # Display prediction history
    st.markdown("---")
    display_prediction_history()


if __name__ == "__main__":
    main()
