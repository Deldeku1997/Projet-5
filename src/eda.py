"""
Exploratory Data Analysis (EDA) Module
Visualize dataset distribution and sample images
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from .config import DATA_DIR, DATASET_CLASSES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataExplorer:
    """Perform EDA on the garbage classification dataset"""
    
    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = data_dir
        self.class_distribution = {}
        
    def count_images_by_class(self, dataset_path):
        """Count number of images in each class"""
        logger.info("Counting images by class...")
        
        self.class_distribution = {}
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        
        for class_name in DATASET_CLASSES:
            class_dir = os.path.join(dataset_path, class_name)
            
            if os.path.exists(class_dir):
                count = len([f for f in os.listdir(class_dir) 
                           if Path(f).suffix.lower() in image_extensions])
                self.class_distribution[class_name] = count
                logger.info(f"{class_name}: {count} images")
            else:
                self.class_distribution[class_name] = 0
                logger.warning(f"Class directory not found: {class_dir}")
        
        return self.class_distribution
    
    def visualize_class_distribution(self, save_path=None):
        """Visualize class distribution as bar chart"""
        if not self.class_distribution:
            logger.warning("No class distribution data available")
            return
        
        plt.figure(figsize=(12, 6))
        classes = list(self.class_distribution.keys())
        counts = list(self.class_distribution.values())
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))
        plt.bar(classes, counts, color=colors, edgecolor='black', linewidth=1.5)
        plt.title('Distribution of Images by Garbage Class', fontsize=16, fontweight='bold')
        plt.xlabel('Garbage Class', fontsize=12)
        plt.ylabel('Number of Images', fontsize=12)
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved distribution plot to {save_path}")
        
        plt.show()
    
    def visualize_sample_images(self, dataset_path, samples_per_class=3, save_path=None):
        """Display sample images from each class"""
        logger.info(f"Visualizing {samples_per_class} sample images per class...")
        
        fig, axes = plt.subplots(len(DATASET_CLASSES), samples_per_class, 
                                figsize=(15, 12))
        fig.suptitle('Sample Images from Each Garbage Class', 
                    fontsize=16, fontweight='bold', y=1.001)
        
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        
        for row, class_name in enumerate(DATASET_CLASSES):
            class_dir = os.path.join(dataset_path, class_name)
            
            if not os.path.exists(class_dir):
                logger.warning(f"Class directory not found: {class_dir}")
                continue
            
            # Get sample images
            images = [f for f in os.listdir(class_dir) 
                     if Path(f).suffix.lower() in image_extensions]
            
            for col in range(samples_per_class):
                ax = axes[row, col]
                
                if col < len(images):
                    img_path = os.path.join(class_dir, images[col])
                    try:
                        import cv2
                        img = cv2.imread(img_path)
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        ax.imshow(img)
                        ax.set_title(class_name, fontweight='bold')
                    except Exception as e:
                        logger.error(f"Error loading image {img_path}: {str(e)}")
                        ax.text(0.5, 0.5, 'Image not available', 
                               ha='center', va='center')
                else:
                    ax.text(0.5, 0.5, 'No image', ha='center', va='center')
                
                ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved sample images plot to {save_path}")
        
        plt.show()
    
    def analyze_class_balance(self):
        """Analyze and report class balance"""
        if not self.class_distribution:
            logger.warning("No class distribution data available")
            return
        
        total_images = sum(self.class_distribution.values())
        
        logger.info("\n" + "="*50)
        logger.info("CLASS BALANCE ANALYSIS")
        logger.info("="*50)
        logger.info(f"Total images: {total_images}")
        
        for class_name, count in self.class_distribution.items():
            percentage = (count / total_images * 100) if total_images > 0 else 0
            logger.info(f"{class_name}: {count} ({percentage:.2f}%)")
        
        # Check for imbalance
        if total_images > 0:
            counts = list(self.class_distribution.values())
            min_count = min(counts)
            max_count = max(counts)
            imbalance_ratio = max_count / min_count if min_count > 0 else 0
            
            logger.info(f"\nImbalance Ratio (max/min): {imbalance_ratio:.2f}")
            
            if imbalance_ratio > 2:
                logger.warning("Dataset is imbalanced! Consider using augmentation.")
            else:
                logger.info("Dataset is relatively balanced.")
    
    def get_summary_statistics(self):
        """Get summary statistics of the dataset"""
        if not self.class_distribution:
            return None
        
        counts = list(self.class_distribution.values())
        return {
            'total_images': sum(counts),
            'num_classes': len([c for c in counts if c > 0]),
            'avg_images_per_class': np.mean(counts),
            'min_images': min(counts),
            'max_images': max(counts),
            'class_distribution': self.class_distribution
        }


def main():
    """Run EDA analysis"""
    logger.info("=" * 50)
    logger.info("EXPLORATORY DATA ANALYSIS (EDA)")
    logger.info("=" * 50)
    
    # Initialize explorer
    explorer = DataExplorer()
    
    # Try to analyze dataset
    raw_data_path = os.path.join(DATA_DIR, 'raw')
    
    if os.path.exists(raw_data_path):
        # Count images
        explorer.count_images_by_class(raw_data_path)
        
        # Analyze balance
        explorer.analyze_class_balance()
        
        # Get summary statistics
        stats = explorer.get_summary_statistics()
        if stats:
            logger.info("\nSummary Statistics:")
            for key, value in stats.items():
                logger.info(f"{key}: {value}")
        
        # Create visualizations
        results_dir = os.path.join(DATA_DIR, '..', 'results')
        os.makedirs(results_dir, exist_ok=True)
        
        explorer.visualize_class_distribution(
            save_path=os.path.join(results_dir, 'class_distribution.png')
        )
        
        explorer.visualize_sample_images(
            raw_data_path,
            samples_per_class=3,
            save_path=os.path.join(results_dir, 'sample_images.png')
        )
    else:
        logger.warning(f"Dataset not found at {raw_data_path}")
        logger.info("Please download the dataset first using data_download.py")


if __name__ == "__main__":
    main()
