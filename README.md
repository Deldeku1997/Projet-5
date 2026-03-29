# RecycleVision - Garbage Image Classification Using Deep Learning

## Project Overview

**RecycleVision** is an end-to-end deep learning application that classifies waste images into 6 categories (plastic, metal, glass, paper, cardboard, and organic) to assist in automating recycling processes. This project uses transfer learning with pre-trained models and deploys an interactive Streamlit interface for real-time predictions.

## 🎯 Project Objectives

1. **Build a robust deep learning model** for garbage image classification
2. **Achieve > 85% accuracy** with balanced precision and recall
3. **Deploy an interactive web application** for real-time predictions
4. **Automate waste sorting** for recycling facilities

## 📊 Dataset

- **Source**: Garbage Classification Dataset (Kaggle)
- **Classes**: 6 waste categories (plastic, metal, glass, paper, cardboard, organic)
- **Size**: ~2,467 images
- **Image Resolution**: 224×224 pixels

## 🏗️ Project Structure

```
Garbage_Image_Classification_Using_DL/
│
├── src/                              # Source code modules
│   ├── __init__.py
│   ├── config.py                     # Configuration settings
│   ├── data_download.py              # Dataset download & preparation
│   ├── preprocessing.py              # Image preprocessing & augmentation
│   ├── eda.py                        # Exploratory Data Analysis
│   ├── model_training.py             # Model training with transfer learning
│   ├── model_evaluation.py           # Model evaluation & comparison
│   └── prediction.py                 # Inference & prediction module
│
├── data/                             # Dataset storage
│   ├── raw/                          # Original images
│   ├── processed/                    # Preprocessed images
│   └── augmented/                    # Augmented images
│
├── models/                           # Trained model files
│   ├── MobileNetV2_best.h5           # Best MobileNetV2 model
│   ├── EfficientNetB0_best.h5        # Best EfficientNetB0 model
│   └── ResNet50_best.h5              # Best ResNet50 model
│
├── results/                          # Analysis & evaluation results
│   ├── class_distribution.png        # Dataset class distribution
│   ├── sample_images.png             # Sample images from each class
│   ├── training_history.png          # Training metrics plots
│   ├── model_comparison.png          # Model performance comparison
│   ├── confusion_matrix.png          # Confusion matrices
│   └── evaluation_report.pkl         # Detailed evaluation metrics
│
├── notebooks/                        # Jupyter notebooks (optional)
│   └── exploration.ipynb             # Interactive analysis notebooks
│
├── main.py                           # Main pipeline script
├── streamlit_app.py                  # Streamlit web application
├── requirements.txt                  # Python dependencies
└── README.md                         # This file

```

## 🚀 Installation & Setup

### 1. Clone or Setup the Project

```bash
cd Garbage_Image_Classification_Using_DL
```

### 2. Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv

# Activate virtual environment
# On Windows
venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Kaggle API (Optional, for automatic dataset download)

```bash
# Create Kaggle API credentials
# 1. Go to https://www.kaggle.com/settings/account
# 2. Download kaggle.json
# 3. Place in ~/.kaggle/kaggle.json
# 4. Set permissions: chmod 600 ~/.kaggle/kaggle.json (Linux/Mac)
```

## 📚 Usage Guide

### Option 1: Run Complete Pipeline

```bash
python main.py
```

This will:
1. Download the dataset from Kaggle
2. Perform exploratory data analysis
3. Preprocess and augment images
4. Train multiple transfer learning models
5. Evaluate models and generate comparison report
6. Select the best model

### Option 2: Step-by-Step Execution

#### Step 1: Download Dataset

```bash
cd src
python data_download.py
```

#### Step 2: Exploratory Data Analysis

```bash
python eda.py
```

#### Step 3: Preprocess Data

```bash
python preprocessing.py
```

#### Step 4: Train Models

```bash
python model_training.py
```

#### Step 5: Evaluate Models

```bash
python model_evaluation.py
```

### Option 3: Run Streamlit App

After training models:

```bash
streamlit run streamlit_app.py
```

Then:
1. Open browser to `http://localhost:8501`
2. Load a trained model from the sidebar
3. Upload garbage image or use camera
4. Get instant predictions with confidence scores

## 🧠 Models Used

### Transfer Learning Models

1. **MobileNetV2**
   - Lightweight and fast
   - Ideal for mobile deployment
   - ~3.5M parameters

2. **EfficientNetB0**
   - Excellent balance of accuracy and efficiency
   - Good performance on image classification
   - ~5.3M parameters

3. **ResNet50**
   - Robust and accurate
   - Well-established architecture
   - ~23.6M parameters

### Model Architecture

```
Base Model (Pretrained on ImageNet)
    ↓
Global Average Pooling
    ↓
Dense Layer (256 units, ReLU)
    ↓
Dropout (0.5)
    ↓
Dense Layer (128 units, ReLU)
    ↓
Dropout (0.3)
    ↓
Output Layer (6 units, Softmax)
```

## 📊 Data Augmentation

Applied augmentation techniques:
- Random rotation (±20°)
- Width shift (20%)
- Height shift (20%)
- Shear transformation (20%)
- Zoom (20%)
- Horizontal flip
- Fill mode: nearest

## 🎯 Performance Metrics

Expected model performance:
- **Accuracy**: > 85%
- **Precision**: Balanced across classes
- **Recall**: High recall for critical waste types
- **F1-Score**: >0.85
- **Inference Time**: <200ms per image

## 📈 Evaluation Results

Models are evaluated on:
1. **Accuracy**: Overall correct predictions
2. **Precision**: Correctness of positive predictions
3. **Recall**: Ability to find all positives
4. **F1-Score**: Harmonic mean of precision and recall
5. **Confusion Matrix**: Class-wise performance breakdown

Results are saved in `results/` folder with:
- Performance comparison charts
- Confusion matrices for each model
- Classification reports
- Training history plots

## 🎨 Streamlit App Features

### Main Features
✅ **Model Selection**: Load different trained models  
✅ **Image Upload**: Upload JPG, PNG, BMP images  
✅ **Camera Capture**: Real-time predictions via webcam  
✅ **Instant Predictions**: Fast inference with confidence scores  
✅ **Top-N Predictions**: View top-3 predictions for transparency  
✅ **User-Friendly UI**: Clean, intuitive interface  
✅ **Class Information**: Detailed information about waste categories  

### Waste Categories
- 🟥 **Plastic**: Bottles, bags, containers, plastic films
- 🟦 **Metal**: Aluminum cans, tin, steel, iron objects
- 🔵 **Glass**: Bottles, jars, transparent/transparent waste
- 📄 **Paper**: Sheets, newspapers, documents, cardstock
- 📦 **Cardboard**: Boxes, packaging, corrugated material
- 🌿 **Organic**: Food waste, leaves, compostable material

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

# Augmentation parameters
ROTATION_RANGE = 20
ZOOM_RANGE = 0.2
```

## 📁 Key Files Description

| File | Purpose |
|------|---------|
| `config.py` | Project configuration and constants |
| `data_download.py` | Download and prepare datasets |
| `preprocessing.py` | Image loading and preprocessing |
| `eda.py` | Exploratory data analysis and visualization |
| `model_training.py` | Train transfer learning models |
| `model_evaluation.py` | Evaluate and compare models |
| `prediction.py` | Make predictions on new images |
| `main.py` | End-to-end pipeline orchestration |
| `streamlit_app.py` | Interactive web application |

## 🚨 Troubleshooting

### Dataset Download Issues
```bash
# If Kaggle API fails, manually download from:
# https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification

# Place downloaded files in:
# data/raw/
```

### Model Loading Issues
```bash
# Ensure TensorFlow version is compatible
pip install --upgrade tensorflow

# Clear cache if needed
rm -rf ~/.keras/models/
```

### Streamlit Issues
```bash
# Clear Streamlit cache
streamlit cache clear

# Reinstall Streamlit
pip install --upgrade streamlit
```

## 📝 Example Usage

### Making Predictions Programmatically

```python
from src.prediction import GarbagePredictor

# Initialize predictor
predictor = GarbagePredictor('models/MobileNetV2_final.h5')

# Predict single image
result = predictor.predict('garbage_image.jpg', top_n=3)

print(f"Predicted Class: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2f}%")
print(f"All Predictions: {result['all_predictions']}")
```

## 🔍 Advanced Features

### Batch Prediction
```python
images = ['image1.jpg', 'image2.jpg', 'image3.jpg']
results = predictor.predict_batch(images, top_n=3)
```

### Custom Image Processing
```python
from src.preprocessing import ImagePreprocessor

preprocessor = ImagePreprocessor()
preprocessed_img = preprocessor.load_and_preprocess_image('image.jpg')
```

## 📚 Learning Resources

- [TensorFlow Documentation](https://www.tensorflow.org)
- [Transfer Learning Guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Image Classification Best Practices](https://www.deeplearningbook.org)

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

**Project**: RecycleVision - Garbage Image Classification Using Deep Learning  
**Type**: End-to-End Deep Learning Application  
**Status**: Complete & Ready for Deployment  

## 📞 Support & Contact

For issues or questions:
1. Check the troubleshooting section
2. Review the project documentation
3. Contact the development team

## 🎓 Learning Outcomes

Through this project, you will learn:
- ✅ End-to-end deep learning pipeline development
- ✅ Transfer learning techniques and best practices
- ✅ Image preprocessing and data augmentation
- ✅ Model training, evaluation, and selection
- ✅ Web application development with Streamlit
- ✅ Model deployment and containerization
- ✅ Real-world problem solving with ML

## 🎯 Next Steps

1. **Optimize Models**: Hyperparameter tuning for better performance
2. **Deploy to Cloud**: Use AWS, Google Cloud, or Azure
3. **Docker Containerization**: Create Docker image for easy deployment
4. **API Development**: Build REST API for model serving
5. **Mobile App**: Create mobile application with TensorFlow Lite
6. **Real-time Processing**: Integrate with camera systems for automated sorting

---

**Made with ❤️ for a cleaner environment** | RecycleVision © 2024
