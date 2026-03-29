"""
Quick Start Guide - Build and Deploy Garbage Image Classification Model
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_download import download_dataset_from_kaggle, download_sample_dataset, prepare_directory_structure
from src.eda import DataExplorer
from src.preprocessing import ImagePreprocessor
from src.model_training import GarbageClassificationModel
from src.model_evaluation import ModelEvaluator
from src.config import DATA_DIR, MODELS_DIR, RESULTS_DIR
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def quick_start():
    """
    Quick start guide for the garbage classification project
    """
    
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║  RecycleVision - Garbage Image Classification               ║
    ║  Quick Start Guide                                           ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    print("""
    This guide will help you set up and run the project quickly.
    
    ✅ STEP 1: Install Dependencies
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Run the following command to install required packages:
    
        pip install -r requirements.txt
    
    This will install:
    - TensorFlow/Keras for deep learning
    - OpenCV for image processing
    - Streamlit for web interface
    - Scikit-learn for metrics
    - And other dependencies
    
    
    ✅ STEP 2: Prepare Dataset
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Option A: Automatic Download from Kaggle (Recommended)
    ────────────────────────────────────────────────────
    1. Set up Kaggle API:
       - Go to https://www.kaggle.com/settings/account
       - Click "Create New Token" to download kaggle.json
       - Place kaggle.json in ~/.kaggle/ directory
    
    2. Run the pipeline (it will auto-download):
       python main.py
    
    
    Option B: Manual Dataset Preparation
    ────────────────────────────────────
    1. Download from Kaggle:
       https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification
    
    2. Extract to data/raw/ directory with structure:
       data/raw/
        ├── plastic/
        ├── metal/
        ├── glass/
        ├── paper/
        ├── cardboard/
        └── organic/
    
    
    ✅ STEP 3: Run the Complete Pipeline
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Run one command to execute the entire pipeline:
    
        python main.py
    
    This will:
    ✓ Download and prepare dataset
    ✓ Perform exploratory data analysis (EDA)
    ✓ Preprocess and augment images
    ✓ Train multiple transfer learning models
      - MobileNetV2 (fast, lightweight)
      - EfficientNetB0 (balanced)
      - ResNet50 (powerful)
    ✓ Evaluate and compare models
    ✓ Select best model
    ✓ Generate evaluation report
    
    Expected Duration: 1-3 hours (depending on hardware)
    
    
    ✅ STEP 4: View Results
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Results saved in 'results/' folder:
    
    📊 Visualizations:
       - class_distribution.png     → Dataset distribution
       - sample_images.png          → Sample images per class
       - training_history.png       → Model training curves
       - model_comparison.png       → Performance comparison
       - confusion_matrix.png       → Classification accuracy
    
    📄 Reports:
       - evaluation_report.pkl      → Detailed metrics
       - training_histories.pkl     → Training data
    
    🤖 Models saved in 'models/' folder:
       - MobileNetV2_best.h5
       - EfficientNetB0_best.h5
       - ResNet50_best.h5
    
    
    ✅ STEP 5: Launch Streamlit App
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Run the interactive web application:
    
        streamlit run streamlit_app.py
    
    Then:
    1. Browser opens automatically to http://localhost:8501
    2. In sidebar, select and load a trained model
    3. Upload a garbage image
    4. Get instant prediction with confidence score!
    
    
    ✅ STEP 6: Make Predictions Programmatically
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Use the prediction module in your code:
    
        from src.prediction import GarbagePredictor
        
        # Load model
        predictor = GarbagePredictor('models/MobileNetV2_best.h5')
        
        # Predict on image
        result = predictor.predict('garbage_image.jpg')
        
        print(result['predicted_class'])      # 'plastic'
        print(result['confidence'])            # 92.5
    
    
    📋 Alternative: Step-by-Step Execution
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    If you prefer executing steps individually:
    
    1. Download dataset:
       python src/data_download.py
    
    2. Perform EDA:
       python src/eda.py
    
    3. Preprocess data:
       python src/preprocessing.py
    
    4. Train models:
       python src/model_training.py
    
    5. Evaluate models:
       python src/model_evaluation.py
    
    6. Launch app:
       streamlit run streamlit_app.py
    
    
    🎯 Expected Performance
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    After training, you should see:
    
    ✓ Accuracy: > 85%
    ✓ Precision: High for all classes
    ✓ Recall: Balanced across classes
    ✓ F1-Score: > 0.85
    ✓ Inference Time: < 200ms per image
    
    
    ❓ Troubleshooting
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Problem: Kaggle API not working
    Solution: 
    - Check kaggle.json is in ~/.kaggle/
    - Set permissions: chmod 600 ~/.kaggle/kaggle.json
    - Or manually download dataset from Kaggle and place in data/raw/
    
    Problem: Out of memory during training
    Solution:
    - Reduce BATCH_SIZE in src/config.py (try 16 or 8)
    - Use smaller model (MobileNetV2 instead of ResNet50)
    - Use fewer EPOCHS (try 10 instead of 20)
    
    Problem: Model not found in Streamlit
    Solution:
    - Ensure models are trained and saved in models/ directory
    - Check model file names match config.py
    - Restart Streamlit with: streamlit run streamlit_app.py
    
    
    📚 Project Structure
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    Garbage_Image_Classification_Using_DL/
    ├── src/                    # Source code modules
    │   ├── config.py          # Configuration
    │   ├── data_download.py   # Download dataset
    │   ├── preprocessing.py   # Preprocess images
    │   ├── eda.py             # Data analysis
    │   ├── model_training.py  # Train models
    │   ├── model_evaluation.py # Evaluate models
    │   └── prediction.py      # Make predictions
    │
    ├── data/                   # Dataset
    │   ├── raw/               # Original images
    │   └── processed/         # Preprocessed images
    │
    ├── models/                 # Trained models
    │   ├── MobileNetV2_best.h5
    │   ├── EfficientNetB0_best.h5
    │   └── ResNet50_best.h5
    │
    ├── results/                # Analysis results
    │   ├── *.png              # Visualizations
    │   └── *.pkl              # Reports
    │
    ├── main.py                 # Main pipeline
    ├── streamlit_app.py        # Web application
    ├── requirements.txt        # Dependencies
    └── README.md              # Full documentation
    
    
    🚀 Next Steps
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    1. Deploy locally: streamlit run streamlit_app.py
    2. Deploy to cloud: Streamlit Cloud, AWS, Google Cloud, Azure
    3. Create API: Build Flask/FastAPI REST API
    4. Dockerize: Create Docker image for deployment
    5. Mobile app: Use TensorFlow Lite for mobile
    
    
    📞 Support & Documentation
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    - README.md: Complete project documentation
    - src/config.py: Configuration parameters
    - src/modules: Each module has docstrings
    
    
    ✨ Happy Classifying! ✨
    
    For questions or issues, refer to README.md
    """)


if __name__ == "__main__":
    quick_start()
