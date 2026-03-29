"""
Data Preprocessing Module - Image resizing, normalization, and augmentation
"""

import os
import cv2
import numpy as np
from pathlib import Path
import logging
import shutil
import random
from sklearn.model_selection import train_test_split

# Import image augmentation - use TensorFlow compatibility layer
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from .config import (
    IMAGE_SIZE, TEST_SIZE, VALIDATION_SIZE, BATCH_SIZE,
    ROTATION_RANGE, WIDTH_SHIFT_RANGE, HEIGHT_SHIFT_RANGE,
    SHEAR_RANGE, ZOOM_RANGE, HORIZONTAL_FLIP, RANDOM_STATE,
    DATA_DIR, DATASET_CLASSES
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Handle image preprocessing and augmentation"""
    
    def __init__(self, image_size=IMAGE_SIZE):
        self.image_size = image_size
        self.augmentation_generator = self._create_augmentation_generator()
        
    def _create_augmentation_generator(self):
        """Create data augmentation generator"""
        return ImageDataGenerator(
            rescale=1./255,
            rotation_range=ROTATION_RANGE,
            width_shift_range=WIDTH_SHIFT_RANGE,
            height_shift_range=HEIGHT_SHIFT_RANGE,
            shear_range=SHEAR_RANGE,
            zoom_range=ZOOM_RANGE,
            horizontal_flip=HORIZONTAL_FLIP,
            fill_mode='nearest'
        )
    
    def load_and_preprocess_image(self, image_path):
        """
        Load and preprocess a single image
        """
        try:
            # Load image
            img = cv2.imread(image_path)
            if img is None:
                logger.warning(f"Failed to load image: {image_path}")
                return None
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            img = cv2.resize(img, self.image_size)
            
            # Normalize pixel values
            img = img.astype('float32') / 255.0
            
            return img
            
        except Exception as e:
            logger.error(f"Error preprocessing image {image_path}: {str(e)}")
            return None
    
    def load_images_from_directory(self, directory_path, class_name):
        """
        Load all images from a directory
        """
        images = []
        labels = []
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        
        try:
            for file_name in os.listdir(directory_path):
                if Path(file_name).suffix.lower() in image_extensions:
                    file_path = os.path.join(directory_path, file_name)
                    img = self.load_and_preprocess_image(file_path)
                    
                    if img is not None:
                        images.append(img)
                        labels.append(class_name)
                        
        except Exception as e:
            logger.error(f"Error loading images from {directory_path}: {str(e)}")
        
        return images, labels
    
    def prepare_dataset(self, data_dir, split={'train': 0.7, 'val': 0.15, 'test': 0.15}):
        """
        Prepare dataset using memory-efficient generators
        Uses flow_from_directory to load images in batches without loading everything to RAM
        """
        from tensorflow.keras.preprocessing.image import ImageDataGenerator as KerasImageDataGenerator
        
        logger.info("Creating data generators for memory-efficient loading...")
        
        # Create a simple training generator from the train folder
        train_dir = os.path.join(data_dir, 'train')
        
        if not os.path.exists(train_dir):
            logger.error(f"Training directory not found: {train_dir}")
            return None, None, None, None
        
        # Data generators
        train_datagen = KerasImageDataGenerator(
            rescale=1./255,
            rotation_range=ROTATION_RANGE,
            width_shift_range=WIDTH_SHIFT_RANGE,
            height_shift_range=HEIGHT_SHIFT_RANGE,
            shear_range=SHEAR_RANGE,
            zoom_range=ZOOM_RANGE,
            horizontal_flip=HORIZONTAL_FLIP,
            fill_mode='nearest',
            validation_split=0.2  # Use 20% for validation from training set
        )
        
        val_datagen = KerasImageDataGenerator(rescale=1./255)
        
        # Create train generator (80% of training data)
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.image_size,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training'
        )
        
        # Create validation generator (20% of training data)
        val_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.image_size,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation'
        )
        
        # Create test generator from remaining data
        test_dir = os.path.join(data_dir, 'test')
        if os.path.exists(test_dir):
            test_generator = val_datagen.flow_from_directory(
                test_dir,
                target_size=self.image_size,
                batch_size=BATCH_SIZE,
                class_mode='categorical',
                shuffle=False
            )
        else:
            logger.warning("No test directory found, using validation set as test set")
            test_generator = val_generator
        
        logger.info(f"Train generator: {len(train_generator)} batches")
        logger.info(f"Validation generator: {len(val_generator)} batches")
        logger.info(f"Test generator: {len(test_generator)} batches")
        
        return train_generator, val_generator, test_generator, None
    
    def get_augmentation_generator(self):
        """Return data augmentation generator"""
        return self.augmentation_generator


def main():
    """Test preprocessing module"""
    logger.info("=" * 60)
    logger.info("IMAGE PREPROCESSING AND AUGMENTATION")
    logger.info("=" * 60)
    
    preprocessor = ImagePreprocessor()
    
    # Try to load dataset
    raw_data_path = os.path.join(DATA_DIR, 'raw')
    
    if os.path.exists(raw_data_path):
        logger.info(f"Loading from: {raw_data_path}")
        train_gen, val_gen, test_gen, _ = preprocessor.prepare_dataset(raw_data_path)
        
        if train_gen is not None:
            logger.info("\n" + "=" * 60)
            logger.info("✓ Dataset generators created successfully!")
            logger.info("=" * 60)
            logger.info(f"Train generator: {len(train_gen)} batches")
            logger.info(f"Validation generator: {len(val_gen)} batches")
            logger.info(f"Test generator: {len(test_gen)} batches")
            logger.info("\nNext: Run python src/model_training.py")
            return train_gen, val_gen, test_gen
        else:
            logger.error("Failed to prepare dataset!")
            return None, None, None
    else:
        logger.warning(f"Dataset directory not found: {raw_data_path}")
        logger.info("Please download the dataset first using: python src/data_download.py")


if __name__ == "__main__":
    main()
