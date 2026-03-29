"""
Initialize src module
"""

__version__ = "1.0.0"
__author__ = "RecycleVision Team"
__description__ = "Garbage Image Classification Using Deep Learning"

# Import main modules
from .config import *
from .prediction import GarbagePredictor
from .preprocessing import ImagePreprocessor
from .eda import DataExplorer
from .model_training import GarbageClassificationModel
from .model_evaluation import ModelEvaluator

__all__ = [
    'GarbagePredictor',
    'ImagePreprocessor',
    'DataExplorer',
    'GarbageClassificationModel',
    'ModelEvaluator'
]
