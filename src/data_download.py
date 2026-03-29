"""
Data Download Module - Download garbage classification dataset from Kaggle
or work with existing local images
"""

import os
import shutil
from pathlib import Path
from .config import DATA_DIR, KAGGLE_DATASET_NAME
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Expected garbage classification classes
GARBAGE_CLASSES = ['plastic', 'metal', 'glass', 'paper', 'cardboard', 'organic']


def verify_existing_dataset():
    """
    Verify if images exist in the expected folder structure
    Expected structure:
    data/raw/train/[class]/[images]
    data/raw/test/[class]/[images]
    Or:
    data/raw/[class]/[images]
    """
    raw_data_path = os.path.join(DATA_DIR, 'raw')
    
    if not os.path.exists(raw_data_path):
        logger.warning(f"Raw data directory not found: {raw_data_path}")
        return False, raw_data_path
    
    # Check for train/test structure
    train_path = os.path.join(raw_data_path, 'train')
    if os.path.exists(train_path):
        logger.info("Found train/test folder structure")
        total_images = 0
        for cls in GARBAGE_CLASSES:
            train_cls_path = os.path.join(train_path, cls)
            if os.path.exists(train_cls_path):
                images = len([f for f in os.listdir(train_cls_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))])
                total_images += images
                logger.info(f"  - {cls}: {images} training images")
        
        test_path = os.path.join(raw_data_path, 'test')
        if os.path.exists(test_path):
            for cls in GARBAGE_CLASSES:
                test_cls_path = os.path.join(test_path, cls)
                if os.path.exists(test_cls_path):
                    images = len([f for f in os.listdir(test_cls_path) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))])
                    total_images += images
                    logger.info(f"  - {cls} (test): {images} images")
        
        if total_images > 0:
            logger.info(f"✓ Total images found: {total_images}")
            return True, raw_data_path
    
    # Check for flat structure (direct class folders)
    else:
        logger.info("Checking for flat folder structure (data/raw/[class]/)")
        total_images = 0
        for cls in GARBAGE_CLASSES:
            cls_path = os.path.join(raw_data_path, cls)
            if os.path.exists(cls_path):
                images = len([f for f in os.listdir(cls_path) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))])
                total_images += images
                logger.info(f"  - {cls}: {images} images")
        
        if total_images > 0:
            logger.info(f"✓ Total images found: {total_images}")
            return True, raw_data_path
    
    logger.warning("No images found in expected structure")
    return False, raw_data_path


def download_dataset_from_kaggle():
    """
    Download dataset from Kaggle using kaggle API (Optional)
    Only used if local images not found
    Requires kaggle.json credentials file
    """
    try:
        import kaggle
        
        logger.info("Starting Kaggle dataset download...")
        dataset_path = os.path.join(DATA_DIR, 'raw')
        os.makedirs(dataset_path, exist_ok=True)
        
        # Download dataset
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET_NAME,
            path=dataset_path,
            unzip=True
        )
        
        logger.info(f"Dataset downloaded successfully to {dataset_path}")
        return dataset_path
        
    except ImportError:
        logger.warning("Kaggle API not installed. Install with: pip install kaggle")
        return None
    except Exception as e:
        logger.error(f"Error downloading dataset: {str(e)}")
        return None


def create_empty_structure():
    """
    Create empty directory structure for user to add images
    """
    logger.info("Creating empty dataset directory structure...")
    
    raw_data_path = os.path.join(DATA_DIR, 'raw')
    os.makedirs(raw_data_path, exist_ok=True)
    
    # Create structure: data/raw/[class]/
    for cls in GARBAGE_CLASSES:
        cls_path = os.path.join(raw_data_path, cls)
        os.makedirs(cls_path, exist_ok=True)
        logger.info(f"Created: {cls_path}")
    
    logger.info(f"\n✓ Directory structure created at {raw_data_path}")
    logger.info(f"\nPlace your garbage images in respective folders:")
    for cls in GARBAGE_CLASSES:
        cls_path = os.path.join(raw_data_path, cls)
        logger.info(f"  - {cls_path}/")
    
    return raw_data_path


def prepare_directory_structure():
    """Create necessary directory structure for datasets"""
    directories = [
        os.path.join(DATA_DIR, 'raw'),
        os.path.join(DATA_DIR, 'processed'),
        os.path.join(DATA_DIR, 'augmented')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created directory: {directory}")


def main():
    """Main function to handle data preparation"""
    logger.info("=" * 60)
    logger.info("DATA DOWNLOAD AND PREPARATION")
    logger.info("=" * 60)
    
    # Create main directory structure
    prepare_directory_structure()
    
    # First, check if images already exist
    logger.info("\n[1/3] Checking for existing images...")
    has_images, dataset_path = verify_existing_dataset()
    
    if has_images:
        logger.info("\n✓ Existing images found! Ready for preprocessing.")
        logger.info(f"Dataset location: {dataset_path}")
        return dataset_path
    
    # If no images, try Kaggle
    logger.info("\n[2/3] No existing images found.")
    logger.info("Attempting to download from Kaggle...")
    kaggle_path = download_dataset_from_kaggle()
    
    if kaggle_path:
        logger.info("✓ Dataset downloaded from Kaggle successfully!")
        return kaggle_path
    
    # If Kaggle fails, create empty structure
    logger.info("\n[3/3] Creating empty directory structure for your images...")
    empty_path = create_empty_structure()
    
    logger.info("\n" + "=" * 60)
    logger.info("NEXT STEPS:")
    logger.info("=" * 60)
    logger.info("1. Add your garbage images to the class folders")
    logger.info("2. Run this script again to verify images")
    logger.info("3. Then run: python src/preprocessing.py")
    logger.info("=" * 60)
    
    return empty_path


if __name__ == "__main__":
    main()
