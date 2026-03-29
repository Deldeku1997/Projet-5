# RecycleVision - Code Walkthrough for Beginners
## Every Line Explained in Simple Language

---

## Table of Contents
1. [Understanding Imports](#understanding-imports)
2. [Configuration File (config.py)](#configurationfile)
3. [Preprocessing Module (preprocessing.py)](#preprocessing-module)
4. [Main Pipeline (main.py)](#main-pipeline)
5. [Prediction Module (prediction.py)](#prediction-module)
6. [Streamlit App (streamlit_app.py)](#streamlit-app)

---

## 🔧 Understanding Imports

### What are imports?

```python
# Imports = Using existing code written by others

# Built-in Python modules (come with Python)
import os                # Work with files & folders
import sys               # Access system variables
import pickle           # Save/load Python objects

# Installed packages (you installed via pip)
import numpy as np            # Math operations on arrays
import pandas as pd          # Work with tables/dataframes
import matplotlib.pyplot as plt  # Make charts
import cv2                   # Process images
from PIL import Image       # Load images
import tensorflow           # Deep learning
from tensorflow.keras.models import load_model  # Load trained models

# Our own modules (files in src/ folder)
from src.config import IMAGE_SIZE, DATASET_CLASSES  # Get settings
from src.preprocessing import ImagePreprocessor     # Use our class
```

### What each package does:

| Package | Used For | Example |
|---------|----------|---------|
| **os** | File operations | Create folders, check if files exist |
| **numpy (np)** | Math arrays | Image data, calculations |
| **cv2** | Image processing | Resize, rotate, convert images |
| **tensorflow.keras** | Deep learning | Build & train neural networks |
| **streamlit (st)** | Web interface | Upload button, display results |

---

## 📋 Configuration File (config.py)

### Full File with Explanations

```python
"""
Configuration file for Garbage Image Classification project
🎯 PURPOSE: Store all settings in ONE PLACE
"""

import os

# ========================= PROJECT PATHS =========================
# These paths help us find our folders

# This gets the project's main folder
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Breakdown:
# os.path.abspath(__file__)     = Full path of this config.py file
# os.path.dirname(...)          = Parent folder (src/)
# os.path.dirname(...)          = Parent of parent (project root)
# Result: "C:\Users\...\Garbage_Image_Classification_Using_DL"

# Create paths for important folders
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')              # Where images are
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')          # Where trained models saved
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')        # Where reports/charts saved

# ==================== DATASET CONFIGURATION ====================
# What waste types we're classifying

DATASET_CLASSES = ['plastic', 'metal', 'glass', 'paper', 'cardboard', 'organic']
# These are the 6 waste types we want to detect
# Index:                  0         1        2        3       4          5

# Count them
NUM_CLASSES = len(DATASET_CLASSES)
# Result: NUM_CLASSES = 6

# ================= IMAGE PREPROCESSING SETTINGS ================
# How we prepare images for the model

IMAGE_SIZE = (224, 224)
# All images will be resized to this size
# Why 224×224? Because pre-trained models expect this size
# Smaller = faster but less detail
# Larger = more detail but slower

TEST_SIZE = 0.2         # Use 20% for testing
VALIDATION_SIZE = 0.1   # Use 10% for validation
# The remaining 70% will be for training

BATCH_SIZE = 32
# Process 32 images at a time (like cooking 32 meals together)
# Larger batch = uses more memory, faster computation
# Smaller batch = uses less memory, slower

RANDOM_STATE = 42
# Use same random number generator every time
# So results are reproducible (same result on rerun)

# ===================== MODEL CONFIGURATION =====================
# Settings for training the neural network

MODEL_NAMES = ['MobileNetV2', 'EfficientNetB0', 'ResNet50']
# We'll train ALL THREE models and compare

EPOCHS = 20
# Go through all training images 20 times
# Each pass = 1 epoch
# More epochs = more learning but slower

LEARNING_RATE = 0.001
# How much to adjust weights each time
# Too high = overshoots (unstable)
# Too low = learns very slowly
# 0.001 is a good middle ground

EARLY_STOPPING_PATIENCE = 5
# If no improvement for 5 epochs, stop training
# Why? Saves time, prevents overfitting

# =================== DATA AUGMENTATION SETTINGS =================
# How to create variations of images for better training

ROTATION_RANGE = 20
# Randomly rotate each image ±20 degrees
# Helps model handle images taken at angles

WIDTH_SHIFT_RANGE = 0.2
# Randomly shift image horizontally 20%
# Helps handle images not perfectly centered

HEIGHT_SHIFT_RANGE = 0.2
# Randomly shift image vertically 20%

SHEAR_RANGE = 0.2
# Randomly skew the image
# Like tilting the camera

ZOOM_RANGE = 0.2
# Randomly zoom in/out 20%
# Helps handle different distances

HORIZONTAL_FLIP = True
# Flip image left-right randomly
# Many garbage items look same flipped

VERTICAL_FLIP = False
# Don't flip up-down (garbage always right-side up)

# ==================== FILE NAMES ====================
# What to name saved files

BEST_MODEL_NAME = 'best_model.h5'
MODEL_WEIGHTS_NAME = 'best_model_weights.h5'
HISTORY_FILE = 'training_history.pkl'
EVALUATION_REPORT = 'evaluation_report.pkl'
CLASS_INDICES_FILE = 'class_indices.pkl'

# ================== KAGGLE CONFIGURATION ==================
# Where to download the dataset from

KAGGLE_DATASET_NAME = 'asdasdasasdas/garbage-classification'
# This is the official dataset
# 6 classes, 2,467 images
# Download from: https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification

RANDOM_SEED = 42
# For reproducibility
```

### How to Use Config

```python
# In other files, import what you need:
from src.config import (
    IMAGE_SIZE,           # Use for resizing
    BATCH_SIZE,          # Use for training
    DATASET_CLASSES,     # Use for labels
    MODELS_DIR,          # Know where to save
    EPOCHS,              # How long to train
    LEARNING_RATE        # Training speed
)

# Example usage:
image = resize_image(image, IMAGE_SIZE)
# Uses values from config.py
```

---

## 📸 Preprocessing Module (preprocessing.py)

### Key Functions Explained

```python
"""
Preprocessing Module
Convert raw images → ready for model
"""

import cv2                              # Image processing
import numpy as np                      # Math operations
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # Augmentation

from config import IMAGE_SIZE, BATCH_SIZE  # Import settings

# ====================  CLASS  ====================
# A class groups related functions together

class ImagePreprocessor:
    """📸 Prepare images for the model"""
    
    def __init__(self, image_size=IMAGE_SIZE):
        """
        Run when we create the object
        
        Parameter:
            image_size: What size to resize to (default: 224,224)
        """
        self.image_size = image_size
        # Store the size to use it later
        
        # Create augmentation generator
        self.augmentation_generator = self._create_augmentation_generator()
    
    def _create_augmentation_generator(self):
        """
        Create tool to augment (rotate/flip/zoom) images
        _ prefix means "private" - for internal use
        """
        return ImageDataGenerator(
            rescale=1./255,              # Divide by 255 (normalize)
            rotation_range=20,           # Random rotation ±20°
            width_shift_range=0.2,       # Random horizontal shift 20%
            height_shift_range=0.2,      # Random vertical shift 20%
            shear_range=0.2,             # Random skew 20%
            zoom_range=0.2,              # Random zoom 20%
            horizontal_flip=True,        # Flip left-right
            fill_mode='nearest'          # Fill empty pixels
        )
    
    def load_and_preprocess_image(self, image_path):
        """
        Load ONE image and prepare it
        
        Parameter:
            image_path: Path to image file like "trash.jpg"
        
        Returns:
            Processed image array (224, 224, 3)
        """
        try:
            # STEP 1: Load the image from disk
            img = cv2.imread(image_path)
            # Result: pixel values in BGR format (0-255)
            
            # STEP 2: Convert color format
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Why? cv2 loads BGR, models expect RGB
            # B=Blue, G=Green, R=Red
            
            # STEP 3: Resize to expected size
            img = cv2.resize(img, self.image_size)  # (224, 224)
            # All images should be same size
            
            # STEP 4: Normalize pixel values
            img = img.astype('float32') / 255.0
            # Convert to float, divide by 255
            # Result: values between 0.0 and 1.0
            
            return img  # ✓ Ready for model!
            
        except Exception as e:
            print(f"Error: {str(e)}")
            return None  # Failed
    
    def load_images_from_directory(self, directory_path, class_name):
        """
        Load ALL images from one folder
        E.g., load all plastic images
        
        Parameters:
            directory_path: Path to folder with images
            class_name: Label (e.g., "plastic")
        
        Returns:
            (list of images, list of labels)
        """
        images = []              # Will store image arrays
        labels = []              # Will store "plastic" labels
        
        # These are image file extensions
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        
        try:
            # Go through each file in folder
            for file_name in os.listdir(directory_path):
                # Check if it's an image
                if Path(file_name).suffix.lower() in image_extensions:
                    # Build full path
                    file_path = os.path.join(directory_path, file_name)
                    
                    # Process this image
                    img = self.load_and_preprocess_image(file_path)
                    
                    if img is not None:  # If successful
                        images.append(img)          # Add image array
                        labels.append(class_name)   # Add label "plastic"
        
        except Exception as e:
            print(f"Error: {str(e)}")
        
        return images, labels
    
    def prepare_dataset(self, data_dir):
        """
        Load ALL images from ALL folders
        Split into train/validation/test
        
        Parameter:
            data_dir: Path to data/raw/ folder
        
        Returns:
            (train_data, val_data, test_data)
            Each containing (images, labels)
        """
        images = []              # All loaded images
        labels = []              # All loaded labels
        
        print("📸 Loading images...")
        
        # Go through each waste class
        for class_name in DATASET_CLASSES:
            # Build path to class folder
            class_dir = os.path.join(data_dir, class_name)
            
            # Check if folder exists
            if not os.path.exists(class_dir):
                print(f"⚠️ Missing: {class_dir}")
                continue
            
            # Load all images from this class
            class_images, class_labels = self.load_images_from_directory(
                class_dir, 
                class_name
            )
            
            # Add to our lists
            images.extend(class_images)
            labels.extend(class_labels)
            
            print(f"✓ {class_name}: {len(class_images)} images")
        
        # Convert lists to numpy arrays
        X = np.array(images)  # Array of image arrays
        y = np.array(labels)  # Array of labels
        
        print(f"✓ Total: {len(X)} images")
        
        # STEP 1: Split 70% train, 30% other
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=0.3,          # 30% for testing
            stratify=y,             # Keep class balance
            random_state=42         # Reproducible
        )
        
        # STEP 2: Split 30% into 50% val, 50% test
        # (So 15% val, 15% test)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            stratify=y_temp,
            random_state=42
        )
        
        print("📊 Data split:")
        print(f"  Train: {len(X_train)} images")
        print(f"  Valid: {len(X_val)} images")
        print(f"  Test:  {len(X_test)} images")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

# ==================== USAGE EXAMPLE ====================

# Create preprocessor
preprocessor = ImagePreprocessor()

# Option 1: Process single image
img = preprocessor.load_and_preprocess_image('trash.jpg')
# Result: array of shape (224, 224, 3)

# Option 2: Load all images
train_data, val_data, test_data = preprocessor.prepare_dataset('data/raw')
X_train, y_train = train_data
# X_train: array of (1700, 224, 224, 3)  ← 1700 images
# y_train: array of (1700,)               ← 1700 labels
```

---

## 🧠 Main Pipeline (main.py)

### Main Flow Explained

```python
"""
Main Pipeline
Run ONE command to do EVERYTHING
"""

import os
import sys
sys.path.insert(0, 'src')  # Add src folder to search path

# Import the tools we need
from src.data_download import download_dataset_from_kaggle
from src.preprocessing import ImagePreprocessor
from src.eda import DataExplorer
from src.model_training import train_multiple_models
from src.model_evaluation import ModelEvaluator

# ==================== MAIN CLASS ====================

class GarbageClassificationPipeline:
    """
    Orchestrator class
    Coordinates all steps of the ML pipeline
    """
    
    def __init__(self):
        """Initialize all tools"""
        self.preprocessor = ImagePreprocessor()     # Tool for image prep
        self.explorer = DataExplorer()              # Tool for analysis
        self.evaluator = ModelEvaluator()           # Tool for testing
        self.trained_models = {}                    # Storage for models
        self.histories = {}                         # Storage for training history
    
    def run_full_pipeline(self):
        """
        RUN EVERYTHING!
        This is the main function
        """
        print("=" * 60)
        print("🚀 GARBAGE CLASSIFICATION PIPELINE")
        print("=" * 60)
        
        # ==================== STEP 1 ====================
        print("\n[STEP 1/6] DATA DOWNLOAD")
        dataset_path = self.download_and_prepare_data()
        # Returns: path to data/raw/ folder with images
        
        if dataset_path is None:
            print("❌ No data!")
            return False  # Error, stop
        
        # ==================== STEP 2 ====================
        print("\n[STEP 2/6] EXPLORATORY DATA ANALYSIS")
        self.perform_eda(dataset_path)
        # Creates charts: distribution, samples
        
        # ==================== STEP 3 ====================
        print("\n[STEP 3/6] PREPROCESSING")
        train_data, val_data, test_data = self.preprocess_data(dataset_path)
        # Returns: 3 tuples of (images, labels)
        
        if train_data is None:
            print("❌ Preprocessing failed!")
            return False
        
        # ==================== STEP 4 ====================
        print("\n[STEP 4/6] TRAINING")
        self.train_models(train_data, val_data)
        # Trains 3 models and saves them
        
        # ==================== STEP 5 ====================
        print("\n[STEP 5/6] EVALUATION")
        self.evaluate_models(test_data)
        # Tests models and creates comparison
        
        # ==================== STEP 6 ====================
        print("\n[STEP 6/6] BEST MODEL SELECTION")
        best_model = self.select_best_model()
        # Picks winner
        
        print("\n" + "=" * 60)
        print("✅ PIPELINE COMPLETE!")
        print("=" * 60)
        print(f"Best Model: {best_model}")
        print(f"Models saved in: {MODELS_DIR}")
        print(f"Results in: {RESULTS_DIR}")
        
        return True  # Success!
    
    def download_and_prepare_data(self):
        """Get images from internet"""
        try:
            # Try downloading from Kaggle
            dataset_path = download_dataset_from_kaggle()
            
            # If that fails, create empty structure
            if dataset_path is None:
                dataset_path = download_sample_dataset()
            
            return dataset_path
            
        except Exception as e:
            print(f"Error: {str(e)}")
            return None
    
    def perform_eda(self, dataset_path):
        """Analyze data"""
        try:
            self.explorer.count_images_by_class(dataset_path)
            self.explorer.analyze_class_balance()
            
            # Create visualizations
            os.makedirs(RESULTS_DIR, exist_ok=True)
            self.explorer.visualize_class_distribution(...)
            self.explorer.visualize_sample_images(...)
            
        except Exception as e:
            print(f"Error: {str(e)}")
    
    # ... and so on for other steps

# ==================== ENTRY POINT ====================

if __name__ == "__main__":
    # This runs only if you run this file directly
    # (not if you import from it)
    
    # Create the pipeline
    pipeline = GarbageClassificationPipeline()
    
    # Run it!
    pipeline.run_full_pipeline()
```

### How to Run It

```bash
# In terminal/command line:
python main.py

# What happens:
# 1. Python reads main.py
# 2. Sees: if __name__ == "__main__":
# 3. Creates: pipeline = GarbageClassificationPipeline()
# 4. Calls: pipeline.run_full_pipeline()
# 5. All 6 steps execute!
```

---

## 🎯 Prediction Module (prediction.py)

### How to Make Predictions

```python
"""
Prediction Module
Use trained model to classify new images
"""

import cv2                                    # Image processing
import numpy as np                            # Math
from tensorflow.keras.models import load_model # Load model

class GarbagePredictor:
    """Use trained model for predictions"""
    
    def __init__(self, model_path):
        """
        Load trained model
        
        Parameter:
            model_path: Path to .h5 file (e.g., "models/MobileNetV2_best.h5")
        """
        try:
            # Load the model from disk
            self.model = load_model(model_path)
            # self.model = Trained neural network ready to use
            
            # Class names in order
            self.class_indices = {
                0: 'plastic',
                1: 'metal',
                2: 'glass',
                3: 'paper',
                4: 'cardboard',
                5: 'organic'
            }
            
            print(f"✓ Model loaded: {model_path}")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    def preprocess_image(self, image_path):
        """
        Prepare image exactly like we did in training
        
        Parameter:
            image_path: Path to image (e.g., "trash.jpg")
        
        Returns:
            Processed array ready for model
        """
        try:
            # STEP 1: Load image
            img = cv2.imread(image_path)
            # Result: pixel array, BGR format, size unknown
            
            # STEP 2: Convert color
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # Now RGB format
            
            # STEP 3: Resize
            img = cv2.resize(img, (224, 224))
            # Now exactly 224×224
            
            # STEP 4: Normalize
            img = img.astype('float32') / 255.0
            # Values now between 0.0 and 1.0
            
            # STEP 5: Add batch dimension
            img = np.expand_dims(img, axis=0)
            # Now shape (1, 224, 224, 3)
            # The 1 = batch size (processing 1 image)
            
            return img
            
        except Exception as e:
            print(f"Error: {str(e)}")
            return None
    
    def predict(self, image_path, top_n=3):
        """
        Make prediction on image
        
        Parameters:
            image_path: Path to image
            top_n: Show top 3 predictions
        
        Returns:
            Dictionary with results
        """
        # Prepare image
        img = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(img, verbose=0)
        # Result: [0.925, 0.052, 0.023, 0.000, 0.000, 0.000]
        # These are probabilities for each class
        # Sum = 1.0
        
        # Find top predictions
        top_indices = np.argsort(predictions[0])[::-1][:top_n]
        # [::-1] = reverse (highest first)
        # [:top_n] = take first N
        
        # Build result
        top_predictions = []
        
        for idx in top_indices:
            class_name = self.class_indices[idx]  # Get name
            confidence = float(predictions[0][idx] * 100)  # Convert to %
            
            top_predictions.append({
                'class': class_name,
                'confidence': confidence
            })
        
        # Final result
        result = {
            'predicted_class': top_predictions[0]['class'],  # Best prediction
            'confidence': top_predictions[0]['confidence'],   # Best confidence
            'all_predictions': top_predictions                # Top 3
        }
        
        return result

# ==================== USAGE EXAMPLE ====================

# Create predictor
predictor = GarbagePredictor('models/MobileNetV2_best.h5')

# Make prediction
result = predictor.predict('garbage.jpg', top_n=3)

# Use results
print(f"Predicted: {result['predicted_class']}")      # plastic
print(f"Confidence: {result['confidence']:.2f}%")    # 92.50%

for pred in result['all_predictions']:
    print(f"  {pred['class']}: {pred['confidence']:.2f}%")
# Output:
#   plastic: 92.50%
#   metal: 5.20%
#   glass: 2.30%
```

---

## 🌐 Streamlit App (streamlit_app.py)

### Web Interface Explained

```python
"""
Streamlit Application
Web interface for users
"""

import streamlit as st              # Web framework
from src.prediction import GarbagePredictor
from src.config import MODELS_DIR

# ==================== PAGE SETUP ====================

# Configure the page
st.set_page_config(
    page_title="RecycleVision",     # Browser tab title
    page_icon="♻️",                  # Browser tab icon
    layout="wide"                    # Use full width
)

# ==================== PAGE SECTIONS ====================

# SECTION 1: Title and Description
st.title("♻️ RecycleVision")
st.markdown("**Garbage Image Classification**")
st.write("""
    Upload a photo of garbage
    AI will identify what type it is!
""")

# SECTION 2: Sidebar - Settings
st.sidebar.title("⚙️ Settings")

# Dropdown to choose model
model_choice = st.sidebar.selectbox(
    "Select a model:",
    ['MobileNetV2', 'EfficientNetB0', 'ResNet50']
)
# User picks one, stored in model_choice variable

# SECTION 3: File Upload
uploaded_file = st.file_uploader(
    "Upload garbage image",
    type=['jpg', 'jpeg', 'png']
)

# SECTION 4: Make Prediction
if uploaded_file is not None:
    # User uploaded a file
    
    # Display the image
    st.image(uploaded_file, caption="Your Image")
    
    # Prediction button
    if st.button("🔍 Classify Image"):
        # User clicked button
        
        # Load model
        model_path = f'models/{model_choice}_best.h5'
        predictor = GarbagePredictor(model_path)
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name
        
        # Make prediction
        result = predictor.predict(tmp_path)
        
        # Show results
        st.success(f"Predicted: {result['predicted_class']}")
        st.write(f"Confidence: {result['confidence']:.2f}%")
        
        # Show all predictions
        st.write("**All Predictions:**")
        for pred in result['all_predictions']:
            st.write(f"- {pred['class']}: {pred['confidence']:.2f}%")
```

### What Streamlit Does

| Code | What It Shows |
|------|---------------|
| `st.title()` | Large heading |
| `st.markdown()` | Formatted text |
| `st.sidebar.*` | Left panel |
| `st.selectbox()` | Dropdown menu |
| `st.file_uploader()` | Upload button |
| `st.image()` | Display image |
| `st.button()` | Clickable button |
| `st.success()` | Green success message |
| `st.write()` | Display text/numbers |

---

## 🔗 How Files Connect

```
config.py
    ↑
    └─ Used by: preprocessing.py, model_training.py, etc.

data_download.py
    ├─ Creates: data/raw/ folder with images
    └─ Used by: main.py

preprocessing.py
    ├─ Reads: data/raw/ images
    ├─ Creates: (X_train, y_train) arrays
    └─ Used by: main.py

eda.py
    ├─ Reads: data/raw/ images
    ├─ Creates: results/*.png charts
    └─ Used by: main.py

model_training.py
    ├─ Reads: (X_train, y_train) from preprocessing
    ├─ Creates: models/*.h5 files
    └─ Used by: main.py

model_evaluation.py
    ├─ Reads: trained models
    ├─ Reads: (X_test, y_test) data
    ├─ Creates: results/confusion_matrix.png
    └─ Used by: main.py

prediction.py
    ├─ Reads: models/*.h5 file
    ├─ Reads: image file
    ├─ Returns: prediction
    └─ Used by: streamlit_app.py

main.py
    ├─ Calls: all functions in order
    └─ Runs: the entire pipeline

streamlit_app.py
    ├─ Allows: user to upload images
    ├─ Calls: prediction.py
    └─ Shows: results to user
```

---

## 💡 Common Code Patterns

### Pattern 1: Try-Except (Error Handling)

```python
try:
    # Try to do something risky
    img = cv2.imread(image_path)
    
except Exception as e:
    # If it fails, do this instead
    print(f"Error: {str(e)}")
    return None
```

Why? Your code doesn't crash, it just shows error message.

### Pattern 2: List Comprehension (Shorthand)

```python
# Instead of:
results = []
for prediction in predictions:
    results.append(prediction * 100)

# Write:
results = [p * 100 for p in predictions]
# Same result, shorter code!
```

### Pattern 3: Class & Method

```python
class Dog:
    def __init__(self, name):       # Constructor
        self.name = name            # Store data
    
    def bark(self):                 # Method
        print(f"{self.name} says woof!")

dog = Dog("Buddy")                  # Create object
dog.bark()                          # Call method
# Output: Buddy says woof!
```

### Pattern 4: Dictionary (Storing Data)

```python
# Create dictionary
result = {
    'class': 'plastic',             # Key: value
    'confidence': 92.5,
    'image': 'trash.jpg'
}

# Access values
print(result['class'])              # plastic
print(result['confidence'])         # 92.5
```

---

## 🎓 Recap: Code Reading Skills

### Skill 1: Understanding Flow

```python
def run():
    # STEP 1
    step1()
    
    # STEP 2
    step2()
    
    # STEP 3
    step3()
```

You can predict: runs in order 1 → 2 → 3

### Skill 2: Understanding Classes

```python
class Tool:
    def __init__(self):  # What to do when created
        pass
    
    def use(self):       # What to do when used
        pass
```

You know: create with `tool = Tool()`, use with `tool.use()`

### Skill 3: Understanding Loops

```python
for item in items:      # Go through each item
    process(item)       # Do something with it
```

You know: runs once per item

### Skill 4: Reading Docstrings

```python
def predict(image_path, top_n=3):
    """
    Make prediction
    
    Parameters:
        image_path: Path to image
        top_n: Show top N predictions
    
    Returns:
        Dictionary with predictions
    """
```

You know: what function does, what it needs, what it returns

---

## ✨ You've Now Learned

✅ How to read and understand the codebase  
✅ What each file does  
✅ How files connect together  
✅ How data flows through the system  
✅ How to modify settings  
✅ How to use the functions  

**Next: Actually run the code and see it work!**

---

**Created for Complete Beginners | Step-by-Step Explanations**
