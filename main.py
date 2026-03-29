"""
Main training pipeline - End-to-end garbage classification
"""

# Initialize TensorFlow first to avoid tensorflow.python import errors
import tensorflow as tf
import os
import sys
import pickle
import logging
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_download import download_dataset_from_kaggle, verify_existing_dataset
from src.preprocessing import ImagePreprocessor
from src.eda import DataExplorer
from src.model_training import GarbageClassificationModel, train_multiple_models
from src.model_evaluation import ModelEvaluator
from src.config import (
    DATA_DIR, MODELS_DIR, RESULTS_DIR, DATASET_CLASSES,
    EPOCHS, MODEL_NAMES
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GarbageClassificationPipeline:
    """End-to-end machine learning pipeline"""
    
    def __init__(self):
        self.preprocessor = ImagePreprocessor()
        self.explorer = DataExplorer()
        self.evaluator = ModelEvaluator()
        self.trained_models = {}
        self.histories = {}
        
    def run_full_pipeline(self):
        """Run complete pipeline from data download to model evaluation"""
        
        logger.info("=" * 60)
        logger.info("GARBAGE CLASSIFICATION - END-TO-END PIPELINE")
        logger.info("=" * 60)
        
        # Step 1: Data Download and Preparation
        logger.info("\n[STEP 1/6] DATA DOWNLOAD AND PREPARATION")
        logger.info("-" * 60)
        dataset_path = self.download_and_prepare_data()
        
        if dataset_path is None:
            logger.error("Failed to prepare dataset. Exiting pipeline.")
            return False
        
        # Step 2: Exploratory Data Analysis
        logger.info("\n[STEP 2/6] EXPLORATORY DATA ANALYSIS")
        logger.info("-" * 60)
        self.perform_eda(dataset_path)
        
        # Step 3: Data Preprocessing
        logger.info("\n[STEP 3/6] DATA PREPROCESSING AND SPLITTING")
        logger.info("-" * 60)
        train_gen, val_gen, test_gen = self.preprocess_data(dataset_path)
        
        if train_gen is None:
            logger.error("Failed to preprocess data. Exiting pipeline.")
            return False
        
        # Step 4: Model Training
        logger.info("\n[STEP 4/6] MODEL TRAINING")
        logger.info("-" * 60)
        self.train_models(train_gen, val_gen)
        
        # Step 5: Model Evaluation
        logger.info("\n[STEP 5/6] MODEL EVALUATION")
        logger.info("-" * 60)
        self.evaluate_models(test_gen)
        
        # Step 6: Best Model Selection
        logger.info("\n[STEP 6/6] BEST MODEL SELECTION")
        logger.info("-" * 60)
        best_model = self.select_best_model()
        
        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info(f"Best Model: {best_model}")
        logger.info(f"Results saved in: {RESULTS_DIR}")
        logger.info(f"Models saved in: {MODELS_DIR}")
        
        return True
    
    def download_and_prepare_data(self):
        """Download and prepare dataset"""
        try:
            # Verify existing dataset
            exists, path = verify_existing_dataset()
            if exists:
                logger.info(f"Found existing dataset at: {path}")
                dataset_path = os.path.join(os.path.dirname(__file__), 'data', 'raw')
                return dataset_path
            
            # Try Kaggle API if dataset doesn't exist
            logger.info("Existing dataset not found, attempting to download from Kaggle...")
            dataset_path = download_dataset_from_kaggle()
            
            return dataset_path
            
        except Exception as e:
            logger.error(f"Error in data preparation: {str(e)}")
            return None
    
    def perform_eda(self, dataset_path):
        """Perform exploratory data analysis"""
        try:
            # Count images by class
            self.explorer.count_images_by_class(dataset_path)
            
            # Analyze balance
            self.explorer.analyze_class_balance()
            
            # Get summary statistics
            stats = self.explorer.get_summary_statistics()
            if stats:
                logger.info("\nDataset Summary:")
                logger.info(f"  Total Images: {stats['total_classes']}")
                logger.info(f"  Average per class: {stats['avg_images_per_class']:.0f}")
            
            # Create visualizations
            os.makedirs(RESULTS_DIR, exist_ok=True)
            self.explorer.visualize_class_distribution(
                save_path=os.path.join(RESULTS_DIR, 'class_distribution.png')
            )
            self.explorer.visualize_sample_images(
                dataset_path,
                samples_per_class=3,
                save_path=os.path.join(RESULTS_DIR, 'sample_images.png')
            )
            
        except Exception as e:
            logger.error(f"Error in EDA: {str(e)}")
    
    def preprocess_data(self, dataset_path):
        """Preprocess and split data using generators"""
        try:
            result = self.preprocessor.prepare_dataset(dataset_path)
            
            if len(result) == 4:
                train_gen, val_gen, test_gen, temp_dir = result
                
                logger.info(f"Data generators created:")
                logger.info(f"  Training batches: {len(train_gen)}")
                logger.info(f"  Validation batches: {len(val_gen)}")
                logger.info(f"  Testing batches: {len(test_gen)}")
                
                return train_gen, val_gen, test_gen
            else:
                logger.error("Failed to prepare dataset generators")
                return None, None, None
            
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None, None
    
    def train_models(self, train_gen, val_gen):
        """Train models using data generators"""
        try:
            from src.model_training import GarbageClassificationModel
            import os
            
            logger.info("Training models with generators...")
            os.makedirs(MODELS_DIR, exist_ok=True)
            
            # Train MobileNetV2 model with generators
            model = GarbageClassificationModel(model_name='MobileNetV2')
            model.build_model()
            
            # Setup callbacks
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=3,
                    restore_best_weights=True,
                    verbose=1
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=2,
                    min_lr=1e-7,
                    verbose=1
                ),
                ModelCheckpoint(
                    os.path.join(MODELS_DIR, f'MobileNetV2_best.h5'),
                    monitor='val_accuracy',
                    save_best_only=True,
                    verbose=1
                )
            ]
            
            # Train using generators
            logger.info("Starting training...")
            history = model.model.fit(
                train_gen,
                epochs=EPOCHS,
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1,
                steps_per_epoch=len(train_gen),
                validation_steps=len(val_gen)
            )
            
            self.trained_models = {'MobileNetV2': model.model}
            self.histories = {'MobileNetV2': history}
            
            # Save model
            model.model.save(os.path.join(MODELS_DIR, 'MobileNetV2_final.h5'))
            logger.info(f"Model saved to {os.path.join(MODELS_DIR, 'MobileNetV2_final.h5')}")
            
        except Exception as e:
            logger.error(f"Error in training: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def evaluate_models(self, test_gen):
        """Evaluate trained models using test generator"""
        try:
            if not self.trained_models:
                logger.warning("No trained models to evaluate")
                return
            
            # Simple evaluation
            logger.info("Evaluating models on test set...")
            for model_name, model in self.trained_models.items():
                results = model.evaluate(test_gen)
                loss, accuracy = results[0], results[1]
                logger.info(f"{model_name}: Loss={loss:.4f}, Accuracy={accuracy:.4f}")
            
            logger.info("Model evaluation complete")
            
        except Exception as e:
            logger.error(f"Error in evaluation: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def select_best_model(self):
        """Select best model based on training"""
        try:
            if self.trained_models:
                best_model_name = list(self.trained_models.keys())[0]
                logger.info(f"\n✅ Best Model Selected: {best_model_name}")
                logger.info(f"Model saved: {os.path.join(MODELS_DIR, f'{best_model_name}_final.h5')}")
                return best_model_name
            
            return None
            
        except Exception as e:
            logger.error(f"Error selecting best model: {str(e)}")
            return None


def main():
    """Main entry point"""
    # Create pipeline
    pipeline = GarbageClassificationPipeline()
    
    # Run full pipeline
    success = pipeline.run_full_pipeline()
    
    if success:
        logger.info("\n✅ Project Setup Complete!")
        logger.info("\nNext Steps:")
        logger.info("1. Review the generated reports in 'results' folder")
        logger.info("2. Run Streamlit app with: streamlit run streamlit_app.py")
        logger.info("3. Upload images to test the model predictions")
    else:
        logger.error("\n❌ Pipeline failed. Please check the logs above.")


if __name__ == "__main__":
    main()
