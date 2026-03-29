"""
Jupyter Notebook for Interactive Development and Testing
Run cells sequentially to train and test the model
"""

# This notebook serves as an interactive development environment
# To use, rename this to .ipynb and use in Jupyter or JupyterLab

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================================
# CELL 1: Import Libraries
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging

from src.data_download import download_dataset_from_kaggle, download_sample_dataset
from src.preprocessing import ImagePreprocessor
from src.eda import DataExplorer
from src.model_training import GarbageClassificationModel
from src.model_evaluation import ModelEvaluator
from src.prediction import GarbagePredictor
from src.config import DATA_DIR, MODELS_DIR, RESULTS_DIR, DATASET_CLASSES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

print("✅ Libraries imported successfully!")


# ============================================================================
# CELL 2: Download and Prepare Dataset
# ============================================================================

def cell_download_data():
    """Download and prepare the dataset"""
    from src.data_download import prepare_directory_structure
    
    print("Preparing directory structure...")
    prepare_directory_structure()
    
    print("Downloading dataset...")
    dataset_path = download_dataset_from_kaggle()
    
    if dataset_path is None:
        print("Kaggle API failed, creating sample structure...")
        dataset_path = download_sample_dataset()
    
    print(f"Dataset ready at: {dataset_path}")
    return dataset_path

# Uncomment to run:
# dataset_path = cell_download_data()


# ============================================================================
# CELL 3: Exploratory Data Analysis
# ============================================================================

def cell_explore_data(dataset_path):
    """Perform exploratory data analysis"""
    explorer = DataExplorer()
    
    print("Analyzing dataset...")
    explorer.count_images_by_class(dataset_path)
    explorer.analyze_class_balance()
    
    stats = explorer.get_summary_statistics()
    print("\nDataset Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print("\nGenerating visualizations...")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    explorer.visualize_class_distribution(
        save_path=os.path.join(RESULTS_DIR, 'class_distribution.png')
    )
    explorer.visualize_sample_images(
        dataset_path,
        samples_per_class=2,
        save_path=os.path.join(RESULTS_DIR, 'sample_images.png')
    )
    
    return stats

# Uncomment to run:
# stats = cell_explore_data(dataset_path)


# ============================================================================
# CELL 4: Preprocess and Split Data
# ============================================================================

def cell_preprocess_data(dataset_path):
    """Preprocess and split dataset"""
    print("Initializing preprocessor...")
    preprocessor = ImagePreprocessor()
    
    print("Loading and preprocessing images...")
    train_data, val_data, test_data = preprocessor.prepare_dataset(dataset_path)
    
    X_train, y_train = train_data
    X_val, y_val = val_data
    X_test, y_test = test_data
    
    print(f"\nData shapes:")
    print(f"  Training:   {X_train.shape}")
    print(f"  Validation: {X_val.shape}")
    print(f"  Testing:    {X_test.shape}")
    
    # Check data augmentation
    print(f"\nData range: [{X_train.min():.2f}, {X_train.max():.2f}]")
    
    return train_data, val_data, test_data

# Uncomment to run:
# train_data, val_data, test_data = cell_preprocess_data(dataset_path)


# ============================================================================
# CELL 5: Train Single Model
# ============================================================================

def cell_train_single_model(train_data, val_data, model_name='MobileNetV2', epochs=5):
    """Train a single model"""
    X_train, y_train = train_data
    X_val, y_val = val_data
    
    print(f"Building {model_name} model...")
    model = GarbageClassificationModel(model_name=model_name)
    model.build_model()
    
    print(f"Training {model_name}...")
    history = model.train(X_train, y_train, X_val, y_val, epochs=epochs)
    
    print(f"Saving model...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save_model()
    
    print(f"Plotting training history...")
    model.plot_training_history(
        save_path=os.path.join(RESULTS_DIR, f'{model_name}_history.png')
    )
    
    return model, history

# Uncomment to run (with small epoch count for testing):
# model, history = cell_train_single_model(train_data, val_data, 'MobileNetV2', epochs=2)


# ============================================================================
# CELL 6: Evaluate Model
# ============================================================================

def cell_evaluate_model(model, test_data, model_name='MobileNetV2'):
    """Evaluate a trained model"""
    X_test, y_test = test_data
    
    print(f"Evaluating {model_name}...")
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_model(model.model, X_test, y_test, model_name)
    
    print(f"\nModel Performance:")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1_score']:.4f}")
    
    print(f"\nPlotting confusion matrix...")
    evaluator.plot_confusion_matrix(
        model_name,
        save_path=os.path.join(RESULTS_DIR, f'{model_name}_confusion_matrix.png')
    )
    
    return evaluator

# Uncomment to run:
# evaluator = cell_evaluate_model(model, test_data, 'MobileNetV2')


# ============================================================================
# CELL 7: Make Predictions on Test Images
# ============================================================================

def cell_predict_images(model_path, image_paths):
    """Make predictions on images"""
    print(f"Loading model...")
    predictor = GarbagePredictor(model_path)
    
    print(f"Making predictions...")
    for image_path in image_paths:
        result = predictor.predict(image_path, top_n=3)
        
        if result:
            print(f"\nImage: {image_path}")
            print(f"  Predicted: {result['predicted_class']}")
            print(f"  Confidence: {result['confidence']:.2f}%")
            print(f"  Top 3 predictions:")
            for pred in result['all_predictions']:
                print(f"    - {pred['class']}: {pred['confidence']:.2f}%")

# Uncomment to run:
# image_paths = ['image1.jpg', 'image2.jpg']  # Replace with actual paths
# cell_predict_images('models/MobileNetV2_best.h5', image_paths)


# ============================================================================
# CELL 8: Compare Multiple Models
# ============================================================================

def cell_compare_models(models_dict, test_data):
    """Compare multiple models"""
    X_test, y_test = test_data
    
    print("Evaluating all models...")
    evaluator = ModelEvaluator()
    evaluator.evaluate_multiple_models(models_dict, X_test, y_test)
    
    print("\nGenerating comparison plot...")
    comparison_df = evaluator.compare_models(
        save_path=os.path.join(RESULTS_DIR, 'model_comparison.png')
    )
    
    print("\nComparison Results:")
    print(comparison_df)
    
    best_model = evaluator.get_best_model()
    print(f"\nBest Model: {best_model}")
    
    return evaluator, comparison_df

# Uncomment to run:
# models_dict = {'MobileNetV2': model1, 'EfficientNetB0': model2}
# evaluator, comparison_df = cell_compare_models(models_dict, test_data)


# ============================================================================
# CELL 9: Full Pipeline
# ============================================================================

def cell_run_full_pipeline():
    """Run complete pipeline"""
    print("\n" + "="*60)
    print("RUNNING FULL PIPELINE")
    print("="*60)
    
    # Download data
    print("\n[STEP 1/6] Downloading dataset...")
    dataset_path = cell_download_data()
    
    # EDA
    print("\n[STEP 2/6] Exploratory Data Analysis...")
    stats = cell_explore_data(dataset_path)
    
    # Preprocess
    print("\n[STEP 3/6] Preprocessing data...")
    train_data, val_data, test_data = cell_preprocess_data(dataset_path)
    
    # Train model
    print("\n[STEP 4/6] Training model...")
    model, history = cell_train_single_model(train_data, val_data, 'MobileNetV2', epochs=5)
    
    # Evaluate
    print("\n[STEP 5/6] Evaluating model...")
    evaluator = cell_evaluate_model(model, test_data, 'MobileNetV2')
    
    print("\n[STEP 6/6] Pipeline complete!")
    print("Results saved in:", RESULTS_DIR)
    print("Models saved in:", MODELS_DIR)

# Uncomment to run:
# cell_run_full_pipeline()


# ============================================================================
# CELL 10: Streamlit App Launch
# ============================================================================

print("""
To launch the Streamlit app in a terminal, run:

    streamlit run streamlit_app.py

Then open your browser to http://localhost:8501
""")


# ============================================================================
# END OF NOTEBOOK
# ============================================================================

if __name__ == "__main__":
    print("""
    This is an interactive development notebook.
    
    You can run individual cells by uncommenting them above.
    
    Recommended workflow:
    1. Uncomment and run Cell 2 (data download)
    2. Uncomment and run Cell 3 (EDA)
    3. Uncomment and run Cell 4 (preprocessing)
    4. Uncomment and run Cell 5 (training)
    5. Uncomment and run Cell 6 (evaluation)
    6. Or run Cell 9 for full pipeline
    """)
