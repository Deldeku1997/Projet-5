# API Reference - RecycleVision

This document provides detailed API documentation for using the RecycleVision modules programmatically.

## Table of Contents
1. [GarbagePredictor](#garbagepredictor)
2. [ImagePreprocessor](#imagepreprocessor)
3. [DataExplorer](#dataexplorer)
4. [GarbageClassificationModel](#garbageclassificationmodel)
5. [ModelEvaluator](#modelevaluator)

---

## GarbagePredictor

### Overview
The `GarbagePredictor` class provides methods to make predictions on garbage images.

### Import
```python
from src.prediction import GarbagePredictor
```

### Initialization
```python
predictor = GarbagePredictor(model_path='models/MobileNetV2_best.h5')
```

### Methods

#### `predict(image_path, top_n=3)`
Make a prediction on a single image.

**Parameters:**
- `image_path` (str): Path to the image file
- `top_n` (int): Number of top predictions to return (default: 3)

**Returns:**
```python
{
    'predicted_class': 'plastic',  # Primary prediction
    'confidence': 92.5,             # Confidence percentage
    'all_predictions': [            # Top N predictions
        {'class': 'plastic', 'confidence': 92.5, 'index': 0},
        {'class': 'metal', 'confidence': 5.2, 'index': 1},
        {'class': 'glass', 'confidence': 2.3, 'index': 2}
    ],
    'image_path': 'path/to/image.jpg'
}
```

**Example:**
```python
result = predictor.predict('garbage.jpg', top_n=3)
print(f"Classified as: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2f}%")
```

#### `predict_batch(image_paths, top_n=3)`
Make predictions on multiple images.

**Parameters:**
- `image_paths` (list): List of image file paths
- `top_n` (int): Number of top predictions per image

**Returns:**
List of prediction results (same format as `predict()`)

**Example:**
```python
images = ['img1.jpg', 'img2.jpg', 'img3.jpg']
results = predictor.predict_batch(images)
for result in results:
    print(result['predicted_class'])
```

#### `predict_from_array(image_array, top_n=3)`
Make prediction from image as numpy array.

**Parameters:**
- `image_array` (numpy.ndarray): Image array (H, W, C)
- `top_n` (int): Number of top predictions

**Returns:**
Prediction dictionary

**Example:**
```python
import cv2
img = cv2.imread('garbage.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
result = predictor.predict_from_array(img)
```

#### `load_model(model_path)`
Load a trained model.

**Parameters:**
- `model_path` (str): Path to model file (.h5)

**Example:**
```python
predictor.load_model('models/ResNet50_best.h5')
```

---

## ImagePreprocessor

### Overview
The `ImagePreprocessor` class handles image loading, resizing, normalization, and augmentation.

### Import
```python
from src.preprocessing import ImagePreprocessor
```

### Initialization
```python
preprocessor = ImagePreprocessor(image_size=(224, 224))
```

### Methods

#### `load_and_preprocess_image(image_path)`
Load and preprocess a single image.

**Parameters:**
- `image_path` (str): Path to image file

**Returns:**
Preprocessed numpy array (224, 224, 3) with values in [0, 1]

**Example:**
```python
img = preprocessor.load_and_preprocess_image('trash.jpg')
print(img.shape)  # (224, 224, 3)
```

#### `load_images_from_directory(directory_path, class_name)`
Load all images from a directory.

**Parameters:**
- `directory_path` (str): Path to directory containing images
- `class_name` (str): Class label for the images

**Returns:**
Tuple of (images_list, labels_list)

**Example:**
```python
images, labels = preprocessor.load_images_from_directory('data/plastic', 'plastic')
```

#### `prepare_dataset(data_dir, split={'train': 0.7, 'val': 0.15, 'test': 0.15})`
Prepare complete dataset with train/val/test split.

**Parameters:**
- `data_dir` (str): Root directory containing class folders
- `split` (dict): Train/validation/test split ratios

**Returns:**
Tuple of ((X_train, y_train), (X_val, y_val), (X_test, y_test))

**Example:**
```python
train_data, val_data, test_data = preprocessor.prepare_dataset('data/raw')
X_train, y_train = train_data
```

#### `get_augmentation_generator()`
Get data augmentation generator.

**Returns:**
ImageDataGenerator instance

**Example:**
```python
aug_gen = preprocessor.get_augmentation_generator()
```

---

## DataExplorer

### Overview
The `DataExplorer` class performs exploratory data analysis on the dataset.

### Import
```python
from src.eda import DataExplorer
```

### Initialization
```python
explorer = DataExplorer()
```

### Methods

#### `count_images_by_class(dataset_path)`
Count images in each class.

**Parameters:**
- `dataset_path` (str): Path to dataset directory

**Returns:**
Dictionary of {class_name: count}

**Example:**
```python
counts = explorer.count_images_by_class('data/raw')
print(counts)  # {'plastic': 500, 'metal': 450, ...}
```

#### `analyze_class_balance()`
Analyze and print class balance statistics.

**Example:**
```python
explorer.analyze_class_balance()
```

#### `visualize_class_distribution(save_path=None)`
Create bar chart of class distribution.

**Parameters:**
- `save_path` (str): Path to save figure

**Example:**
```python
explorer.visualize_class_distribution('results/distribution.png')
```

#### `visualize_sample_images(dataset_path, samples_per_class=3, save_path=None)`
Display sample images from each class.

**Parameters:**
- `dataset_path` (str): Path to dataset
- `samples_per_class` (int): Number of samples per class
- `save_path` (str): Path to save figure

**Example:**
```python
explorer.visualize_sample_images('data/raw', samples_per_class=4, 
                                save_path='results/samples.png')
```

#### `get_summary_statistics()`
Get dataset summary statistics.

**Returns:**
Dictionary with statistics

**Example:**
```python
stats = explorer.get_summary_statistics()
print(f"Total images: {stats['total_images']}")
```

---

## GarbageClassificationModel

### Overview
The `GarbageClassificationModel` class builds and trains transfer learning models.

### Import
```python
from src.model_training import GarbageClassificationModel
```

### Initialization
```python
model = GarbageClassificationModel(model_name='MobileNetV2')
```

### Parameters
- `model_name` (str): One of 'MobileNetV2', 'EfficientNetB0', 'ResNet50'

### Methods

#### `build_model()`
Build transfer learning model architecture.

**Returns:**
Keras model instance

**Example:**
```python
keras_model = model.build_model()
keras_model.summary()
```

#### `train(X_train, y_train, X_val, y_val, epochs=20)`
Train the model.

**Parameters:**
- `X_train`, `y_train`: Training data
- `X_val`, `y_val`: Validation data
- `epochs` (int): Number of training epochs

**Returns:**
Training history

**Example:**
```python
history = model.train(X_train, y_train, X_val, y_val, epochs=20)
```

#### `train_with_augmentation(X_train, y_train, X_val, y_val, augmentation_generator=None, epochs=20)`
Train with data augmentation.

**Parameters:**
- Data as above
- `augmentation_generator`: ImageDataGenerator instance

**Example:**
```python
history = model.train_with_augmentation(X_train, y_train, X_val, y_val, epochs=20)
```

#### `save_model(model_path=None)`
Save trained model to disk.

**Parameters:**
- `model_path` (str): Path to save model

**Example:**
```python
model.save_model('models/my_model.h5')
```

#### `plot_training_history(save_path=None)`
Plot training accuracy and loss curves.

**Parameters:**
- `save_path` (str): Path to save figure

**Example:**
```python
model.plot_training_history('results/training.png')
```

---

## ModelEvaluator

### Overview
The `ModelEvaluator` class evaluates and compares trained models.

### Import
```python
from src.model_evaluation import ModelEvaluator
```

### Initialization
```python
evaluator = ModelEvaluator()
```

### Methods

#### `evaluate_model(model, X_test, y_test, model_name='Model')`
Evaluate a single model.

**Parameters:**
- `model`: Trained Keras model
- `X_test`, `y_test`: Test data
- `model_name` (str): Name of the model

**Returns:**
Dictionary with metrics

**Example:**
```python
results = evaluator.evaluate_model(keras_model, X_test, y_test, 'MobileNetV2')
print(results['accuracy'])
```

#### `evaluate_multiple_models(models_dict, X_test, y_test)`
Evaluate multiple models.

**Parameters:**
- `models_dict` (dict): {model_name: keras_model}
- `X_test`, `y_test`: Test data

**Returns:**
Dictionary of results per model

**Example:**
```python
models = {'MobileNetV2': model1, 'ResNet50': model2}
results = evaluator.evaluate_multiple_models(models, X_test, y_test)
```

#### `compare_models(save_path=None)`
Create comparison plot of all models.

**Parameters:**
- `save_path` (str): Path to save figure

**Returns:**
Pandas DataFrame with comparison

**Example:**
```python
df_comparison = evaluator.compare_models('results/comparison.png')
print(df_comparison)
```

#### `plot_confusion_matrix(model_name, save_path=None)`
Plot confusion matrix for a model.

**Parameters:**
- `model_name` (str): Name of model
- `save_path` (str): Path to save figure

**Example:**
```python
evaluator.plot_confusion_matrix('MobileNetV2', 'results/cm.png')
```

#### `get_best_model()`
Get best model based on F1-score.

**Returns:**
Best model name (str)

**Example:**
```python
best_model = evaluator.get_best_model()
print(f"Best model: {best_model}")
```

#### `save_evaluation_report(file_path=None)`
Save evaluation results to pickle file.

**Parameters:**
- `file_path` (str): Path to save report

**Example:**
```python
evaluator.save_evaluation_report('results/report.pkl')
```

---

## Configuration

### Import Configuration
```python
from src.config import *
```

### Key Configuration Variables
```python
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
DATASET_CLASSES = ['plastic', 'metal', 'glass', 'paper', 'cardboard', 'organic']
NUM_CLASSES = 6
```

---

## Complete Example

```python
from src.prediction import GarbagePredictor
from src.preprocessing import ImagePreprocessor
from src.eda import DataExplorer
from src.model_training import GarbageClassificationModel
from src.model_evaluation import ModelEvaluator
import os

# 1. Explore Dataset
explorer = DataExplorer()
explorer.count_images_by_class('data/raw')
explorer.analyze_class_balance()

# 2. Preprocess
preprocessor = ImagePreprocessor()
train_data, val_data, test_data = preprocessor.prepare_dataset('data/raw')

# 3. Train Model
model = GarbageClassificationModel('MobileNetV2')
model.build_model()
X_train, y_train = train_data
X_val, y_val = val_data
model.train(X_train, y_train, X_val, y_val)
model.save_model('models/my_model.h5')

# 4. Evaluate
X_test, y_test = test_data
evaluator = ModelEvaluator()
results = evaluator.evaluate_model(model.model, X_test, y_test, 'MobileNetV2')
print(f"Accuracy: {results['accuracy']:.4f}")

# 5. Make Predictions
predictor = GarbagePredictor('models/my_model.h5')
result = predictor.predict('garbage_image.jpg')
print(f"Predicted: {result['predicted_class']}")
```

---

**Version**: 1.0  
**Last Updated**: 2024
