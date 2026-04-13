"""
Feature Extraction Module - LBP and Histogram features
"""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from pathlib import Path
import matplotlib.pyplot as plt


class FeatureExtractor:
    """Feature extractor for face recognition using LBP and Histogram methods"""
    
    def __init__(self, lbp_radius=2, lbp_neighbors=16, n_bins=256, image_size=(64, 64)):
        """Initialize feature extractor with optimized parameters"""
        self.lbp_radius = lbp_radius
        self.lbp_neighbors = lbp_neighbors
        self.n_bins = n_bins
        self.image_size = image_size
    
    def extract_lbp_spatial(self, image, grid_size=(4, 4)):
        """
        Extract Spatial LBP histogram - divides image into grid and computes LBP for each cell
        
        Args:
            image: Input grayscale image
            grid_size: (rows, cols) for grid division
        
        Returns:
            features: Concatenated LBP histograms from all grid cells
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        h, w = image.shape
        grid_h, grid_w = h // grid_size[0], w // grid_size[1]
        
        features = []
        
        for i in range(grid_size[0]):
            for j in range(grid_size[1]):
                cell = image[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
                
                lbp = local_binary_pattern(cell, self.lbp_neighbors, self.lbp_radius, method='uniform')
                n_bins_lbp = self.lbp_neighbors + 2
                hist, _ = np.histogram(lbp.ravel(), bins=n_bins_lbp, range=(0, n_bins_lbp), density=True)
                features.extend(hist)
        
        return np.array(features)
    
    def extract_lbp(self, image, method='uniform'):
        """
        Extract Local Binary Pattern features using multi-scale approach
        
        Args:
            image: Input grayscale image
            method: 'uniform' for uniform patterns or 'default'
        
        Returns:
            hist: LBP histogram feature vector
        """
        return self.extract_lbp_spatial(image, grid_size=(4, 4))
    
    def extract_histogram(self, image, n_bins=None):
        """
        Extract histogram features from image intensity
        
        Args:
            image: Input grayscale image
            n_bins: Number of histogram bins
        
        Returns:
            hist: Intensity histogram feature vector
        """
        if n_bins is None:
            n_bins = self.n_bins
        
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        hist, _ = np.histogram(image.ravel(), bins=n_bins, range=(0, 256), density=True)
        
        return hist
    
    
    
    def extract_batch(self, images, feature_type='lbp'):
        """
        Extract features from a batch of images
        
        Args:
            images: List or array of images
            feature_type: 'lbp', 'histogram', 'hog', or 'combined'
        
        Returns:
            features: Feature matrix
        """
        features = []
        
        for img in images:
            if isinstance(img, (str, Path)):
                img = cv2.imread(str(img))
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            if feature_type == 'lbp':
                feat = self.extract_lbp(img)
            elif feature_type == 'histogram':
                feat = self.extract_histogram(img)
            else:
                raise ValueError(f"Unknown feature type: {feature_type}")
            
            features.append(feat)
        
        return np.array(features)


def visualize_lbp(image_path, output_path):
    """Visualize LBP patterns"""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    extractor = FeatureExtractor()
    
    lbp_image = local_binary_pattern(img, 8, 1, method='uniform')
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(lbp_image, cmap='viridis')
    axes[1].set_title('LBP Pattern')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"Saved LBP visualization to {output_path}")


def visualize_histogram(image_path, output_path):
    """Visualize histogram features"""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    
    extractor = FeatureExtractor()
    
    hist_features = extractor.extract_histogram(img)
    
    plt.figure(figsize=(10, 4))
    plt.bar(range(len(hist_features)), hist_features)
    plt.title('Histogram Features')
    plt.xlabel('Pixel Intensity')
    plt.ylabel('Normalized Frequency')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    
    print(f"Saved histogram visualization to {output_path}")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    extractor = FeatureExtractor()
    print("FeatureExtractor initialized successfully")
    print(f"LBP feature size: {len(extractor.extract_lbp(np.zeros((100, 100), dtype=np.uint8)))}")
    print(f"Histogram feature size: {len(extractor.extract_histogram(np.zeros((100, 100), dtype=np.uint8)))}")
