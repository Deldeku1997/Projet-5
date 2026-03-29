"""
Streamlit Application for Garbage Image Classification
Interactive UI for waste categorization
"""

import streamlit as st
import os
import numpy as np
import cv2
from PIL import Image
import tempfile
import sys

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.prediction import GarbagePredictor
from src.config import DATASET_CLASSES, MODELS_DIR

# Configure page
st.set_page_config(
    page_title="RecycleVision - Garbage Classification",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
        .main {
            padding: 0rem 0rem;
        }
        .metric-card {
            background-color: #f0f2f6;
            padding: 1.5rem;
            border-radius: 0.5rem;
            text-align: center;
            margin: 0.5rem;
        }
        .prediction-box {
            background-color: #e8f5e9;
            padding: 1.5rem;
            border-radius: 0.5rem;
            border-left: 5px solid #4caf50;
            margin: 1rem 0;
        }
        .class-plastic { background-color: #ff6b6b; }
        .class-metal { background-color: #4ecdc4; }
        .class-glass { background-color: #45b7d1; }
        .class-paper { background-color: #ffa07a; }
        .class-cardboard { background-color: #d4a574; }
        .class-organic { background-color: #98d8c8; }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False


def load_predictor(model_path):
    """Load the predictor model"""
    try:
        predictor = GarbagePredictor(model_path)
        st.session_state.predictor = predictor
        st.session_state.model_loaded = True
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


def get_color_for_class(class_name):
    """Get color for waste class"""
    colors = {
        'plastic': '#ff6b6b',
        'metal': '#4ecdc4',
        'glass': '#45b7d1',
        'paper': '#ffa07a',
        'cardboard': '#d4a574',
        'organic': '#98d8c8'
    }
    return colors.get(class_name, '#95e1d3')


def main():
    # Header
    col1, col2 = st.columns([1, 4])
    with col1:
        st.markdown("♻️", unsafe_allow_html=True)
    with col2:
        st.title("RecycleVision")
        st.markdown("**Garbage Image Classification Using Deep Learning**")
    
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("🎛️ Configuration")
    
    # Model selection
    st.sidebar.subheader("Model Selection")
    
    available_models = []
    if os.path.exists(MODELS_DIR):
        available_models = [f for f in os.listdir(MODELS_DIR) if f.endswith('.h5')]
    
    if available_models:
        selected_model = st.sidebar.selectbox(
            "Choose a trained model:",
            available_models
        )
        model_path = os.path.join(MODELS_DIR, selected_model)
        
        if st.sidebar.button("Load Model", use_container_width=True, type="primary"):
            with st.spinner("Loading model..."):
                load_predictor(model_path)
                st.sidebar.success("✅ Model loaded successfully!")
    else:
        st.sidebar.warning(
            "No trained models found. Please train a model first using the training scripts."
        )
    
    # About section
    st.sidebar.markdown("---")
    st.sidebar.subheader("📋 About RecycleVision")
    st.sidebar.info(
        """
        RecycleVision is an AI-powered application that classifies waste images 
        into categories:
        - 🟥 Plastic
        - 🟦 Metal
        - 🔵 Glass
        - 📄 Paper
        - 📦 Cardboard
        - 🌿 Organic
        
        **Upload an image of garbage, and our deep learning model will predict 
        its category with confidence scores.**
        """
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "Built with ❤️ using Python, TensorFlow, and Streamlit"
    )
    
    # Main content
    if st.session_state.model_loaded:
        st.success("✅ Model is loaded and ready for predictions")
    else:
        st.warning("⚠️ Please load a model from the sidebar to make predictions")
    
    st.markdown("---")
    
    # Tabs for different input modes
    tab1, tab2, tab3 = st.tabs(["📸 Upload Image", "📷 Camera", "About"])
    
    with tab1:
        st.subheader("Upload Garbage Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload a clear image of garbage for classification"
        )
        
        if uploaded_file is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Uploaded Image:**")
                st.image(uploaded_file, use_column_width=True)
            
            with col2:
                if st.button("🔍 Classify Image", use_container_width=True, type="primary"):
                    if st.session_state.model_loaded:
                        with st.spinner("Analyzing image..."):
                            # Save uploaded file temporarily
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                                tmp_file.write(uploaded_file.read())
                                tmp_path = tmp_file.name
                            
                            # Make prediction
                            result = st.session_state.predictor.predict(tmp_path, top_n=3)
                            
                            # Clean up
                            os.unlink(tmp_path)
                            
                            if result:
                                # Display results
                                predicted_class = result['predicted_class']
                                confidence = result['confidence']
                                
                                st.markdown(f"""
                                    <div class="prediction-box">
                                        <h3>🎯 Prediction Result</h3>
                                        <h2 style="color: {get_color_for_class(predicted_class)};">
                                            {predicted_class.upper()}
                                        </h2>
                                        <p style="font-size: 1.3em; font-weight: bold;">
                                            Confidence: {confidence:.2f}%
                                        </p>
                                    </div>
                                """, unsafe_allow_html=True)
                                
                                # Show all predictions
                                st.markdown("**Top Predictions:**")
                                
                                for idx, pred in enumerate(result['all_predictions'], 1):
                                    progress_value = pred['confidence'] / 100
                                    col1, col2 = st.columns([3, 1])
                                    with col1:
                                        st.progress(
                                            progress_value,
                                            text=f"{pred['class'].upper()}: {pred['confidence']:.2f}%"
                                        )
                                    with col2:
                                        st.metric("", f"{pred['confidence']:.1f}%")
                    else:
                        st.error("Please load a model first!")
    
    with tab2:
        st.subheader("📷 Capture with Camera")
        
        picture = st.camera_input("Take a picture of garbage")
        
        if picture is not None:
            if st.button("🔍 Classify from Camera", use_container_width=True, type="primary"):
                if st.session_state.model_loaded:
                    with st.spinner("Analyzing image..."):
                        # Process camera image
                        img = Image.open(picture)
                        
                        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                            img.save(tmp_file.name)
                            tmp_path = tmp_file.name
                        
                        # Make prediction
                        result = st.session_state.predictor.predict(tmp_path, top_n=3)
                        
                        # Clean up
                        os.unlink(tmp_path)
                        
                        if result:
                            predicted_class = result['predicted_class']
                            confidence = result['confidence']
                            
                            st.markdown(f"""
                                <div class="prediction-box">
                                    <h3>🎯 Prediction Result</h3>
                                    <h2 style="color: {get_color_for_class(predicted_class)};">
                                        {predicted_class.upper()}
                                    </h2>
                                    <p style="font-size: 1.3em; font-weight: bold;">
                                        Confidence: {confidence:.2f}%
                                    </p>
                                </div>
                            """, unsafe_allow_html=True)
                            
                            st.markdown("**Top Predictions:**")
                            for idx, pred in enumerate(result['all_predictions'], 1):
                                progress_value = pred['confidence'] / 100
                                col1, col2 = st.columns([3, 1])
                                with col1:
                                    st.progress(
                                        progress_value,
                                        text=f"{pred['class'].upper()}: {pred['confidence']:.2f}%"
                                    )
                                with col2:
                                    st.metric("", f"{pred['confidence']:.1f}%")
                else:
                    st.error("Please load a model first!")
    
    with tab3:
        st.subheader("About RecycleVision")
        
        st.markdown("""
        ### 🌍 Project Overview
        
        RecycleVision is an AI-powered application that classifies waste images 
        into categories to assist in automated recycling and waste management.
        
        ### 🎯 Waste Categories
        
        The application classifies garbage into 6 main categories:
        
        | Category | Description |
        |----------|-------------|
        | 🟥 **Plastic** | Plastic bottles, bags, containers |
        | 🟦 **Metal** | Aluminum cans, tin, steel, iron |
        | 🔵 **Glass** | Glass bottles, jars, containers |
        | 📄 **Paper** | Paper sheets, newspapers, documents |
        | 📦 **Cardboard** | Cardboard boxes, packaging |
        | 🌿 **Organic** | Food waste, leaves, compost |
        
        ### 🧠 Technology Stack
        
        - **Deep Learning Framework**: TensorFlow / Keras
        - **Transfer Learning**: MobileNetV2, EfficientNetB0, ResNet50
        - **Image Processing**: OpenCV, PIL
        - **Web Application**: Streamlit
        - **Programming Language**: Python
        
        ### 📊 Model Performance
        
        The trained models achieve:
        - **Accuracy**: > 85%
        - **F1-Score**: Balanced performance across classes
        - **Inference Time**: Fast real-time predictions
        
        ### 🚀 Use Cases
        
        1. **Smart Recycling Bins**: Automatically sort waste
        2. **Municipal Waste Management**: Reduce manual labor
        3. **Educational Tools**: Teach waste segregation
        4. **Environmental Analytics**: Track waste composition
        
        ### 📝 How to Use
        
        1. **Load a Model**: Select and load a trained model from the sidebar
        2. **Upload Image**: Upload an image of garbage (JPG, PNG, BMP)
        3. **Get Prediction**: Click "Classify Image" to get predictions
        4. **View Results**: See the predicted category and confidence score
        
        ### 📚 Dataset
        
        - **Source**: Garbage Classification Dataset from Kaggle
        - **Classes**: 6 waste categories
        - **Total Images**: 2,467+ images
        - **Image Size**: 224×224 pixels
        
        ### 📧 Support
        
        For questions or issues, please refer to the project documentation 
        or contact the development team.
        """)
        
        st.markdown("---")
        st.markdown(
            "<p style='text-align: center; color: gray;'>"
            "Made with ❤️ for a cleaner environment | © 2024 RecycleVision"
            "</p>",
            unsafe_allow_html=True
        )


if __name__ == "__main__":
    main()
