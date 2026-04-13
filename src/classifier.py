"""
Classifier Module - KNN Classifier for Face Recognition
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score


class FaceClassifier:
    """KNN-based face classifier"""
    
    def __init__(self, k=3, metric='euclidean'):
        """
        Initialize the classifier
        
        Args:
            k: Number of neighbors
            metric: Distance metric ('euclidean' or 'cosine')
        """
        self.k = k
        self.metric = 'euclidean' if metric == 'euclidean' else 'cosine'
        self.knn = None
        self.is_fitted = False
    
    def fit(self, X_train, y_train):
        """
        Train the KNN classifier
        
        Args:
            X_train: Training features
            y_train: Training labels
        """
        self.knn = KNeighborsClassifier(
            n_neighbors=self.k,
            metric=self.metric,
            weights='uniform'
        )
        self.knn.fit(X_train, y_train)
        self.is_fitted = True
        print(f"KNN trained with k={self.k}, metric={self.metric}")
    
    def predict(self, X):
        """
        Predict class labels
        
        Args:
            X: Feature matrix
        
        Returns:
            predictions: Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")
        return self.knn.predict(X)
    
    def predict_proba(self, X):
        """
        Get prediction probabilities
        
        Args:
            X: Feature matrix
        
        Returns:
            probabilities: Class probability estimates
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")
        return self.knn.predict_proba(X)
    
    def score(self, X, y):
        """
        Compute accuracy score
        
        Args:
            X: Feature matrix
            y: True labels
        
        Returns:
            accuracy: Classification accuracy
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")
        return self.knn.score(X, y)
    
    def get_neighbors(self, X, n_neighbors=None):
        """
        Get nearest neighbors
        
        Args:
            X: Query points
            n_neighbors: Number of neighbors to return
        
        Returns:
            distances: Distances to neighbors
            indices: Indices of neighbors
        """
        if n_neighbors is None:
            n_neighbors = self.k
        return self.knn.kneighbors(X, n_neighbors=n_neighbors)
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation
        
        Args:
            X: Feature matrix
            y: Labels
            cv: Number of folds
        
        Returns:
            scores: Cross-validation scores
        """
        scores = cross_val_score(self.knn, X, y, cv=cv)
        return scores


def train_and_evaluate(X, y, k_values=[3, 5], test_size=0.3, random_state=42):
    """
    Train and evaluate KNN classifiers with different k values
    
    Args:
        X: Feature matrix
        y: Labels
        k_values: List of k values to test
        test_size: Proportion of data for testing
        random_state: Random seed
    
    Returns:
        results: Dictionary with results for each configuration
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    results = {}
    
    for k in k_values:
        for metric in ['euclidean', 'cosine']:
            config_name = f"k{k}_{metric}"
            
            clf = FaceClassifier(k=k, metric=metric)
            clf.fit(X_train, y_train)
            
            y_pred = clf.predict(X_test)
            accuracy = clf.score(X_test, y_test)
            
            results[config_name] = {
                'classifier': clf,
                'accuracy': accuracy,
                'y_pred': y_pred,
                'y_test': y_test,
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'k': k,
                'metric': metric
            }
            
            print(f"{config_name}: Accuracy = {accuracy:.4f}")
    
    return results



if __name__ == "__main__":
    X = np.random.rand(100, 50)
    y = np.random.randint(0, 5, 100)
    
    clf = FaceClassifier(k=3, metric='euclidean')
    clf.fit(X[:80], y[:80])
    
    accuracy = clf.score(X[80:], y[80:])
    print(f"Test accuracy: {accuracy:.4f}")
