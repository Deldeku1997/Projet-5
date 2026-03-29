"""
Prediction Module - Make predictions on new images
"""

import os
import cv2
import numpy as np
import pickle
import logging

# Initialize TensorFlow first to avoid tensorflow.python import errors
import tensorflow as tf
from tensorflow.keras.models import load_model

from .config import IMAGE_SIZE, DATASET_CLASSES, MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GarbagePredictor:
    """Make predictions on garbage images"""
    
    def __init__(self, model_path=None):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model
        """
        self.model = None
        self.class_indices = {i: cls for i, cls in enumerate(DATASET_CLASSES)}
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load trained model"""
        try:
            self.model = load_model(model_path)
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for prediction
        
        Args:
            image_path: Path to image file
            
        Returns:
            Preprocessed image array
        """
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                logger.error(f"Failed to load image: {image_path}")
                return None
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            img = cv2.resize(img, IMAGE_SIZE)
            
            # Normalize pixel values
            img = img.astype('float32') / 255.0
            
            # Add batch dimension
            img = np.expand_dims(img, axis=0)
            
            return img
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            return None
    
    def predict(self, image_path, top_n=3):
        """
        Make prediction on an image
        
        Args:
            image_path: Path to image file
            top_n: Number of top predictions to return
            
        Returns:
            Dictionary with predictions
        """
        if self.model is None:
            logger.error("Model not loaded")
            return None
        
        # Preprocess image
        img = self.preprocess_image(image_path)
        if img is None:
            return None
        
        # Make prediction
        predictions = self.model.predict(img, verbose=0)
        
        # Get top predictions
        top_indices = np.argsort(predictions[0])[::-1][:top_n]
        top_predictions = []
        
        for idx in top_indices:
            class_name = self.class_indices[idx]
            confidence = float(predictions[0][idx] * 100)
            top_predictions.append({
                'class': class_name,
                'confidence': confidence,
                'index': int(idx)
            })
        
        result = {
            'predicted_class': top_predictions[0]['class'],
            'confidence': top_predictions[0]['confidence'],
            'all_predictions': top_predictions,
            'image_path': image_path
        }
        
        logger.info(f"Prediction for {image_path}:")
        logger.info(f"  Class: {result['predicted_class']}")
        logger.info(f"  Confidence: {result['confidence']:.2f}%")
        
        return result
    
    def predict_batch(self, image_paths, top_n=3):
        """
        Make predictions on multiple images
        
        Args:
            image_paths: List of image paths
            top_n: Number of top predictions
            
        Returns:
            List of prediction results
        """
        results = []
        
        for image_path in image_paths:
            result = self.predict(image_path, top_n)
            if result:
                results.append(result)
        
        return results
    
    def predict_from_array(self, image_array, top_n=3):
        """
        Make prediction from image array
        
        Args:
            image_array: Image as numpy array (H, W, C)
            top_n: Number of top predictions
            
        Returns:
            Dictionary with predictions
        """
        if self.model is None:
            logger.error("Model not loaded")
            return None
        
        try:
            # Normalize if not already normalized
            if image_array.max() > 1.0:
                image_array = image_array.astype('float32') / 255.0
            
            # Add batch dimension
            img = np.expand_dims(image_array, axis=0)
            
            # Make prediction
            predictions = self.model.predict(img, verbose=0)
            
            # Get top predictions
            top_indices = np.argsort(predictions[0])[::-1][:top_n]
            top_predictions = []
            
            for idx in top_indices:
                class_name = self.class_indices[idx]
                confidence = float(predictions[0][idx] * 100)
                top_predictions.append({
                    'class': class_name,
                    'confidence': confidence,
                    'index': int(idx)
                })
            
            result = {
                'predicted_class': top_predictions[0]['class'],
                'confidence': top_predictions[0]['confidence'],
                'all_predictions': top_predictions
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            return None


def main():
    """Test prediction module"""
    logger.info("Prediction module ready")


if __name__ == "__main__":
    main()
