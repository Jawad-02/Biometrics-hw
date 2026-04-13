"""
Similarity Computation Module - Euclidean and Cosine similarity
"""

import numpy as np
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity


class SimilarityCalculator:
    """Calculator for similarity metrics between feature vectors"""
    
    @staticmethod
    def euclidean_distance(f1, f2):
        """
        Compute Euclidean distance between two feature vectors
        
        Args:
            f1: First feature vector
            f2: Second feature vector
        
        Returns:
            distance: Euclidean distance
        """
        return np.sqrt(np.sum((f1 - f2) ** 2))
    
    @staticmethod
    def cosine_similarity(f1, f2):
        """
        Compute Cosine similarity between two feature vectors
        
        Args:
            f1: First feature vector
            f2: Second feature vector
        
        Returns:
            similarity: Cosine similarity (1 = identical, 0 = orthogonal)
        """
        dot_product = np.dot(f1, f2)
        norm_f1 = np.linalg.norm(f1)
        norm_f2 = np.linalg.norm(f2)
        
        if norm_f1 == 0 or norm_f2 == 0:
            return 0.0
        
        return dot_product / (norm_f1 * norm_f2)
    
    

if __name__ == "__main__":
    calc = SimilarityCalculator()
    
    f1 = np.array([1, 2, 3, 4])
    f2 = np.array([1, 1, 3, 4])
    
    print(f"Euclidean distance: {calc.euclidean_distance(f1, f2)}")
    print(f"Cosine similarity: {calc.cosine_similarity(f1, f2)}")

