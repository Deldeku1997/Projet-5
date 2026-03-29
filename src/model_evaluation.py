"""
Model Evaluation Module - Evaluate and compare models
"""

import os
import numpy as np
import pickle
import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

# Initialize TensorFlow first to avoid tensorflow.python import errors
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

from .config import NUM_CLASSES, RESULTS_DIR, DATASET_CLASSES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Evaluate trained models"""
    
    def __init__(self):
        self.evaluation_results = {}
        self.confusion_matrices = {}
        
    def evaluate_model(self, model, X_test, y_test, model_name='Model'):
        """
        Evaluate a single model
        
        Args:
            model: Trained Keras model
            X_test: Test images
            y_test: Test labels
            model_name: Name of the model
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Store results
        self.evaluation_results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred,
            'predictions_proba': y_pred_proba,
            'confusion_matrix': cm
        }
        
        self.confusion_matrices[model_name] = cm
        
        logger.info(f"{model_name} Results:")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1-Score:  {f1:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
    
    def evaluate_multiple_models(self, models_dict, X_test, y_test):
        """
        Evaluate multiple models
        
        Args:
            models_dict: Dictionary of {model_name: model}
            X_test: Test images
            y_test: Test labels
        """
        logger.info("=" * 50)
        logger.info("EVALUATING MULTIPLE MODELS")
        logger.info("=" * 50)
        
        for model_name, model in models_dict.items():
            self.evaluate_model(model, X_test, y_test, model_name)
        
        return self.evaluation_results
    
    def plot_confusion_matrix(self, model_name, save_path=None):
        """Plot confusion matrix for a model"""
        if model_name not in self.confusion_matrices:
            logger.warning(f"No confusion matrix found for {model_name}")
            return
        
        cm = self.confusion_matrices[model_name]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=DATASET_CLASSES,
                   yticklabels=DATASET_CLASSES,
                   cbar_kws={'label': 'Count'})
        plt.title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {save_path}")
        
        plt.show()
    
    def plot_all_confusion_matrices(self, save_dir=RESULTS_DIR):
        """Plot confusion matrices for all models"""
        for model_name in self.confusion_matrices.keys():
            save_path = os.path.join(save_dir, f'{model_name}_confusion_matrix.png')
            self.plot_confusion_matrix(model_name, save_path)
    
    def compare_models(self, save_path=None):
        """Compare performance of multiple models"""
        if not self.evaluation_results:
            logger.warning("No evaluation results available")
            return
        
        # Create comparison dataframe
        comparison_data = []
        for model_name, results in self.evaluation_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score']
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        
        logger.info("\n" + "=" * 50)
        logger.info("MODEL COMPARISON")
        logger.info("=" * 50)
        logger.info(df_comparison.to_string(index=False))
        
        # Visualize comparison
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(df_comparison))
        width = 0.2
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        
        for i, metric in enumerate(metrics):
            ax.bar(x + (i - 1.5) * width, df_comparison[metric], width, 
                  label=metric, color=colors[i])
        
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_comparison['Model'])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved comparison plot to {save_path}")
        
        plt.show()
        
        return df_comparison
    
    def generate_classification_report(self, model_name):
        """Generate classification report for a model"""
        if model_name not in self.evaluation_results:
            logger.warning(f"No evaluation results for {model_name}")
            return
        
        y_pred = self.evaluation_results[model_name]['predictions']
        
        # Note: We need original test labels to generate the report
        # This would be passed during evaluation
        logger.info(f"\nClassification Report for {model_name}:")
    
    def get_best_model(self):
        """Get the best model based on F1-score"""
        if not self.evaluation_results:
            logger.warning("No evaluation results available")
            return None
        
        best_model = max(self.evaluation_results.items(), 
                        key=lambda x: x[1]['f1_score'])
        
        logger.info(f"\nBest Model: {best_model[0]}")
        logger.info(f"F1-Score: {best_model[1]['f1_score']:.4f}")
        
        return best_model[0]
    
    def save_evaluation_report(self, file_path=None):
        """Save evaluation report to file"""
        if file_path is None:
            file_path = os.path.join(RESULTS_DIR, 'evaluation_report.pkl')
        
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as f:
            pickle.dump(self.evaluation_results, f)
        
        logger.info(f"Evaluation report saved to {file_path}")


def main():
    """Test evaluation module"""
    logger.info("Evaluation module ready")


if __name__ == "__main__":
    main()
