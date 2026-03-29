# QUICK REFERENCE GUIDE

## 🚀 Quick Start (Copy & Paste)

```powershell
# 1. Navigate to project
cd "c:\Users\Devendra Kumar\OneDrive\Desktop\GUVI\Project\Garbage_Image_Classification_Using_DL"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run complete pipeline
python main.py

# 4. View results
# Check: results/ folder for visualizations and metrics
# Check Console for detailed logs
```

---

## 📋 Common Commands

### Data Preparation
```powershell
# Check dataset and prepare images
python src/data_download.py

# Preprocess images (resize, normalize, split)
python src/preprocessing.py
```

### Model Training
```powershell
# Train all models (MobileNetV2, EfficientNetB0, ResNet50)
python main.py

# Or train individual modules
python src/model_training.py
python src/model_evaluation.py
```

### Web Interface
```powershell
# Launch Streamlit app
streamlit run streamlit_app.py

# Open browser: http://localhost:8501
```

### Verification
```powershell
# Check project setup
python setup_project.py

# Check TensorFlow/GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices())"

# Check installed packages
pip list
```

---

## 📊 Output Files

After running `python main.py` or individual scripts, check:

```
results/
├── class_distribution.png        # Bar chart of class distribution
├── sample_images.png             # Sample images from each class
├── training_history.png          # Training/validation metrics
├── model_comparison.png          # Performance comparison chart
├── confusion_matrices.png        # Confusion matrices for each model
├── training_histories.pkl        # Serialized training histories
└── evaluation_report.pkl         # Detailed metrics and comparisons

models/
├── MobileNetV2_best.h5          # Best MobileNetV2 checkpoint
├── EfficientNetB0_best.h5       # Best EfficientNetB0 checkpoint
├── ResNet50_best.h5             # Best ResNet50 checkpoint
└── [model_name]_final.h5        # Final trained models
```

---

## 🔧 Configuration

Edit `src/config.py` to customize:

```python
# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Training parameters
EPOCHS = 20
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5

# Data splitting
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Data Augmentation
ROTATION_RANGE = 20
ZOOM_RANGE = 0.2
WIDTH_SHIFT_RANGE = 0.2
HEIGHT_SHIFT_RANGE = 0.2
```

---

## 🎯 Dataset Info

```
Total Images: 2,527
Classes: 6
├── plastic:   482 images
├── metal:     410 images
├── glass:     501 images
├── paper:     594 images
├── cardboard: 403 images
└── organic:   137 images

Train: 70% (1,768 images)
Validation: 15% (379 images)
Test: 15% (380 images)
```

---

## 🐛 Troubleshooting

### Install package
```powershell
pip install <package_name>
```

### Reinstall all dependencies
```powershell
pip install -r requirements.txt --upgrade --force-reinstall
```

### Clear cache
```powershell
# Remove Python cache
rmdir /s /q __pycache__
rmdir /s /q src\__pycache__

# Clear Keras cache
rmdir /s /q %USERPROFILE%\.keras
```

### Check Python version
```powershell
python --version
# Should be 3.9+
```

---

## 📈 Performance Tips

1. **Reduce training time**:
   - Decrease `EPOCHS` in `config.py`
   - Use smaller sample for testing: `subset of data/raw/`

2. **Improve accuracy**:
   - Increase `EPOCHS` (20→30-50)
   - Reduce `LEARNING_RATE` (0.001→0.0001)
   - Ensemble multiple models

3. **Use GPU** (much faster):
   - Ensure TensorFlow GPU version installed
   - Check: `python -c "import tensorflow as tf; print(tf.sysconfig.get_build_info()['cuda_version'])"`

---

## 🔍 Debugging

Run with verbose logging:
```powershell
# Add this to your Python script
import logging
logging.basicConfig(level=logging.DEBUG)
```

Check module imports:
```powershell
python -c "from src.model_training import GarbageClassificationModel; print('OK')"
```

Verify dataset:
```powershell
python -c "import os; print(os.listdir('data/raw/train/'))"
```

---

## 💾 Save/Load Models

```python
from src.prediction import GarbagePredictor

# Load trained model
predictor = GarbagePredictor('models/MobileNetV2_final.h5')

# Predict on image
result = predictor.predict('image.jpg', top_n=3)
print(result)
```

---

## 🌐 Deploy Model

**Local Web App:**
```powershell
streamlit run streamlit_app.py
```

**Build Docker Container** (advanced):
```powershell
docker build -t garbage-classifier .
docker run -p 8501:8501 garbage-classifier
```

---

## 📚 Learn More

- **TensorFlow Docs**: https://www.tensorflow.org
- **Keras Guide**: https://keras.io
- **Streamlit Docs**: https://docs.streamlit.io
- **Transfer Learning**: https://cs231n.github.io/transfer-learning

---

**Last Updated**: March 29, 2026  
**Status**: ✅ Production Ready
