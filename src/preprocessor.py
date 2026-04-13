"""
Preprocessing Module - Histogram Equalization and Normalization
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


class ImagePreprocessor:
    """Image preprocessing for face recognition"""
    
    def __init__(self, target_size=(128, 128)):
        """Initialize preprocessor with target image size"""
        self.target_size = target_size
    
    def grayscale(self, image):
        """Convert image to grayscale"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def resize(self, image, size=None):
        """Resize image to target size"""
        if size is None:
            size = self.target_size
        return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    
    def histogram_equalization(self, image):
        """
        Apply histogram equalization to improve contrast
        
        Args:
            image: Input grayscale image
        
        Returns:
            equalized: Histogram equalized image
        """
        return cv2.equalizeHist(image)
    
    
    def normalize(self, image, method='minmax'):
        """
        Normalize pixel values
        
        Args:
            image: Input image
            method: 'minmax' for [0,1] range or 'standard' for z-score
        
        Returns:
            normalized: Normalized image
        """
        if method == 'minmax':
            min_val = image.min()
            max_val = image.max()
            if max_val - min_val > 0:
                return (image - min_val) / (max_val - min_val)
            return image
        elif method == 'standard':
            mean = image.mean()
            std = image.std()
            if std > 0:
                return (image - mean) / std
            return image - mean
        return image
    
    def preprocess(self, image):
        """
        Full preprocessing pipeline
        
        Args:
            image: Input image (color or grayscale)
        
        Returns:
            processed: Preprocessed grayscale image
        """
        gray = self.grayscale(image)
        
        resized = self.resize(gray)
        
        processed = self.histogram_equalization(resized)
        
        normalized = self.normalize(processed)
        
        return normalized
    


def create_preprocessing_comparison(image_path, output_path):
    """Create a before/after comparison of preprocessing"""
    img = cv2.imread(str(image_path))
    
    preprocessor = ImagePreprocessor()
    
    gray = preprocessor.grayscale(img)
    resized = preprocessor.resize(gray)
    equalized = preprocessor.histogram_equalization(resized)
    normalized = preprocessor.normalize(equalized)
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    axes[0].imshow(gray, cmap='gray')
    axes[0].set_title('Grayscale')
    axes[0].axis('off')
    
    axes[1].imshow(resized, cmap='gray')
    axes[1].set_title('Resized')
    axes[1].axis('off')
    
    axes[2].imshow(equalized, cmap='gray')
    axes[2].set_title('Histogram Equalized')
    axes[2].axis('off')
    
    axes[3].imshow(normalized, cmap='gray')
    axes[3].set_title('Normalized')
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"Saved preprocessing comparison to {output_path}")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    preprocessor = ImagePreprocessor()
    print("ImagePreprocessor initialized successfully")
