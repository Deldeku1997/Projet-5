"""
Configuration file for Garbage Image Classification project
"""

import os

# Project Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Dataset Configuration
DATASET_CLASSES = ['plastic', 'metal', 'glass', 'paper', 'cardboard', 'organic']
NUM_CLASSES = len(DATASET_CLASSES)
IMAGE_SIZE = (224, 224)
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1
BATCH_SIZE = 32
RANDOM_STATE = 42

# Model Configuration
MODEL_NAMES = ['MobileNetV2', 'EfficientNetB0', 'ResNet50']
EPOCHS = 20
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5

# Data Augmentation Parameters
ROTATION_RANGE = 20
WIDTH_SHIFT_RANGE = 0.2
HEIGHT_SHIFT_RANGE = 0.2
SHEAR_RANGE = 0.2
ZOOM_RANGE = 0.2
HORIZONTAL_FLIP = True
VERTICAL_FLIP = False

# File Names
BEST_MODEL_NAME = 'best_model.h5'
MODEL_WEIGHTS_NAME = 'best_model_weights.h5'
HISTORY_FILE = 'training_history.pkl'
EVALUATION_REPORT = 'evaluation_report.pkl'
CLASS_INDICES_FILE = 'class_indices.pkl'

# Kaggle Dataset Configuration
KAGGLE_DATASET_NAME = 'asdasdasasdas/garbage-classification'  # 6 classes dataset
RANDOM_SEED = 42
