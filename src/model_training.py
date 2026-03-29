"""
Model Training Module - Train transfer learning models for garbage classification
"""

import os
import numpy as np
import pickle
import logging
from pathlib import Path
import matplotlib.pyplot as plt

# Initialize TensorFlow first to avoid tensorflow.python import errors
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model

from sklearn.preprocessing import LabelEncoder

from .config import (
    IMAGE_SIZE, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    EARLY_STOPPING_PATIENCE, NUM_CLASSES, MODELS_DIR,
    RESULTS_DIR, DATASET_CLASSES, RANDOM_STATE
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GarbageClassificationModel:
    """Build and train transfer learning models"""
    
    def __init__(self, model_name='MobileNetV2'):
        """
        Initialize model with transfer learning
        
        Args:
            model_name: 'MobileNetV2', 'EfficientNetB0', or 'ResNet50'
        """
        self.model_name = model_name
        self.model = None
        self.history = None
        self.label_encoder = LabelEncoder()
        self.class_indices = None
        
    def _get_base_model(self):
        """Get pretrained base model"""
        if self.model_name == 'MobileNetV2':
            base_model = MobileNetV2(
                input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                include_top=False
            )
            preprocess_fn = mobilenet_preprocess
        elif self.model_name == 'EfficientNetB0':
            base_model = EfficientNetB0(
                input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                include_top=False
            )
            preprocess_fn = efficientnet_preprocess
        elif self.model_name == 'ResNet50':
            base_model = ResNet50(
                input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                include_top=False
            )
            preprocess_fn = mobilenet_preprocess
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        return base_model, preprocess_fn
    
    def build_model(self):
        """Build transfer learning model"""
        logger.info(f"Building {self.model_name} model...")
        
        # Get base model
        base_model, _ = self._get_base_model()
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom layers
        inputs = Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
        
        x = base_model(inputs, training=False)
        x = GlobalAveragePooling2D()(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.5)(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(NUM_CLASSES, activation='softmax')(x)
        
        self.model = Model(inputs, outputs)
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Model {self.model_name} built successfully!")
        self.model.summary()
        
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=EPOCHS):
        """
        Train the model
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            epochs: Number of epochs
        """
        # Build model if not already built
        if self.model is None:
            self.build_model()
        
        # Convert labels to one-hot encoding
        y_train_cat = to_categorical(y_train, NUM_CLASSES)
        y_val_cat = to_categorical(y_val, NUM_CLASSES)
        
        logger.info(f"Starting training for {self.model_name}...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                os.path.join(MODELS_DIR, f'{self.model_name}_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train_cat,
            batch_size=BATCH_SIZE,
            epochs=epochs,
            validation_data=(X_val, y_val_cat),
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info(f"Training completed for {self.model_name}")
        
        return self.history
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                os.path.join(MODELS_DIR, f'{self.model_name}_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train_cat,
            batch_size=BATCH_SIZE,
            epochs=epochs,
            validation_data=(X_val, y_val_cat),
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info(f"Training completed for {self.model_name}")
        
        return self.history
    
    def train_with_augmentation(self, X_train, y_train, X_val, y_val, 
                                augmentation_generator=None, epochs=EPOCHS):
        """Train with data augmentation"""
        if self.model is None:
            self.build_model()
        
        y_train_cat = to_categorical(y_train, NUM_CLASSES)
        y_val_cat = to_categorical(y_val, NUM_CLASSES)
        
        logger.info(f"Starting training with augmentation for {self.model_name}...")
        
        # Default augmentation if not provided
        if augmentation_generator is None:
            augmentation_generator = ImageDataGenerator(
                rescale=1./255,
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                shear_range=0.2,
                zoom_range=0.2,
                horizontal_flip=True,
                fill_mode='nearest'
            )
        
        # Validation generator (only rescaling)
        val_generator = ImageDataGenerator(rescale=1./255)
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                os.path.join(MODELS_DIR, f'{self.model_name}_best.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train with augmentation
        self.history = self.model.fit(
            augmentation_generator.flow(X_train, y_train_cat, batch_size=BATCH_SIZE),
            steps_per_epoch=len(X_train) // BATCH_SIZE,
            epochs=epochs,
            validation_data=val_generator.flow(X_val, y_val_cat, batch_size=BATCH_SIZE),
            validation_steps=len(X_val) // BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info(f"Training with augmentation completed for {self.model_name}")
        
        return self.history
    
    def plot_training_history(self, save_path=None):
        """Plot training and validation metrics"""
        if self.history is None:
            logger.warning("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy
        axes[0].plot(self.history.history['accuracy'], label='Train Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Val Accuracy')
        axes[0].set_title(f'{self.model_name} - Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss
        axes[1].plot(self.history.history['loss'], label='Train Loss')
        axes[1].plot(self.history.history['val_loss'], label='Val Loss')
        axes[1].set_title(f'{self.model_name} - Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved training plot to {save_path}")
        
        plt.show()
    
    def save_model(self, model_path=None):
        """Save trained model"""
        if self.model is None:
            logger.warning("No model to save")
            return
        
        if model_path is None:
            model_path = os.path.join(MODELS_DIR, f'{self.model_name}_final.h5')
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.model.save(model_path)
        logger.info(f"Model saved to {model_path}")
    
    def load_model(self, model_path):
        """Load trained model"""
        self.model = load_model(model_path)
        logger.info(f"Model loaded from {model_path}")


def train_multiple_models(X_train, y_train, X_val, y_val, model_names=['MobileNetV2', 'EfficientNetB0']):
    """Train multiple transfer learning models"""
    logger.info("=" * 50)
    logger.info("TRAINING MULTIPLE MODELS")
    logger.info("=" * 50)
    
    trained_models = {}
    histories = {}
    
    for model_name in model_names:
        logger.info(f"\n{'='*50}")
        logger.info(f"Training {model_name}")
        logger.info(f"{'='*50}")
        
        model = GarbageClassificationModel(model_name=model_name)
        model.build_model()
        
        history = model.train(X_train, y_train, X_val, y_val, epochs=EPOCHS)
        
        model.save_model()
        model.plot_training_history(
            save_path=os.path.join(RESULTS_DIR, f'{model_name}_history.png')
        )
        
        trained_models[model_name] = model
        histories[model_name] = history
    
    return trained_models, histories


if __name__ == "__main__":
    logger.info("Run this module with prepared dataset")
