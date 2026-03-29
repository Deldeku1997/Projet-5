"""
Setup and Validation Script for Garbage Image Classification Project
Checks all dependencies and creates necessary directories
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_python_version():
    """Check Python version"""
    python_version = sys.version_info
    logger.info(f"Python Version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 9):
        logger.error("Python 3.9+ required")
        return False
    return True


def check_required_packages():
    """Check if all required packages are installed"""
    required_packages = [
        'numpy', 'pandas', 'opencv-python', 'pillow', 'scikit-learn',
        'tensorflow', 'keras', 'matplotlib', 'seaborn', 'streamlit', 'tqdm'
    ]
    
    logger.info("Checking required packages...")
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package if package != 'opencv-python' else 'cv2')
            logger.info(f"  ✓ {package}")
        except ImportError:
            logger.warning(f"  ✗ {package} - NOT INSTALLED")
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing packages: {', '.join(missing_packages)}")
        logger.info("Run: pip install -r requirements.txt")
        return False
    
    logger.info("All packages installed!")
    return True


def create_directory_structure():
    """Create necessary directories"""
    logger.info("Creating directory structure...")
    
    directories = [
        'data/raw',
        'data/processed',
        'data/augmented',
        'models',
        'results',
        'notebooks',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"  ✓ {directory}/")
    
    return True


def verify_imports():
    """Verify all module imports work"""
    logger.info("Verifying imports...")
    
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
        from src.config import (
            IMAGE_SIZE, BATCH_SIZE, EPOCHS, 
            DATA_DIR, MODELS_DIR, RESULTS_DIR
        )
        logger.info("  ✓ config module")
        
        from src.data_download import verify_existing_dataset
        logger.info("  ✓ data_download module")
        
        from src.preprocessing import ImagePreprocessor
        logger.info("  ✓ preprocessing module")
        
        from src.model_training import GarbageClassificationModel
        logger.info("  ✓ model_training module")
        
        from src.model_evaluation import ModelEvaluator
        logger.info("  ✓ model_evaluation module")
        
        from src.prediction import GarbagePredictor
        logger.info("  ✓ prediction module")
        
        logger.info("All imports successful!")
        return True
        
    except ImportError as e:
        logger.error(f"Import error: {str(e)}")
        return False


def main():
    """Run all checks"""
    logger.info("=" * 60)
    logger.info("GARBAGE CLASSIFICATION - PROJECT SETUP VERIFICATION")
    logger.info("=" * 60)
    
    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_required_packages),
        ("Directory Structure", create_directory_structure),
        ("Module Imports", verify_imports),
    ]
    
    results = []
    for check_name, check_func in checks:
        logger.info(f"\n[CHECK] {check_name}")
        logger.info("-" * 60)
        try:
            result = check_func()
            results.append((check_name, result))
        except Exception as e:
            logger.error(f"Error during check: {str(e)}")
            results.append((check_name, False))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("SETUP SUMMARY")
    logger.info("=" * 60)
    
    all_passed = True
    for check_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"{check_name}: {status}")
        if not result:
            all_passed = False
    
    logger.info("=" * 60)
    
    if all_passed:
        logger.info("\n✓ All checks passed! Project is ready to use.")
        logger.info("\nNext steps:")
        logger.info("1. Run: python src/data_download.py (to prepare dataset)")
        logger.info("2. Run: python src/preprocessing.py (to preprocess images)")
        logger.info("3. Run: python main.py (to run full pipeline)")
        logger.info("4. Or run: streamlit run streamlit_app.py (for web interface)")
        return 0
    else:
        logger.error("\n✗ Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
