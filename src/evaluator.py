"""
Evaluation Module - Comprehensive metrics and visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, r2_score, mean_squared_error, mean_absolute_error,
    classification_report
)
from sklearn.metrics import roc_curve, auc
from pathlib import Path
import json


class FaceRecognitionEvaluator:
    """Comprehensive evaluator for face recognition systems"""
    
    def __init__(self, results_dir):
        """Initialize evaluator with results directory"""
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = {}
    
    def compute_classification_metrics(self, y_true, y_pred, average='weighted'):
        """
        Compute classification metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            average: Averaging method for multi-class
        
        Returns:
            metrics: Dictionary of computed metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0),
            'r2_score': r2_score(y_true, y_pred),
        }
        
        return metrics
    
    def compute_similarity_metrics(self, y_true, y_pred):
        """
        Compute similarity/regression metrics
        
        Args:
            y_true: True similarity values
            y_pred: Predicted similarity values
        
        Returns:
            metrics: Dictionary of computed metrics
        """
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        }
        
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, label_encoder, config_name, max_classes=20):
        """
        Plot and save confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            label_encoder: Dictionary mapping indices to names
            config_name: Name for this configuration
            max_classes: Maximum number of classes to display
        """
        cm = confusion_matrix(y_true, y_pred)
        
        unique_labels = np.unique(np.concatenate([y_true, y_pred]))
        
        if len(unique_labels) > max_classes:
            top_labels = sorted(unique_labels, key=lambda x: -np.sum(y_true == x))[:max_classes]
            cm_limited = cm[np.ix_(top_labels, top_labels)]
        else:
            top_labels = unique_labels
            cm_limited = cm
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        sns.heatmap(cm_limited, annot=False, cmap='Blues', ax=ax,
                   xticklabels=top_labels, yticklabels=top_labels)
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title(f'Confusion Matrix - {config_name}\n(Top {len(top_labels)} classes)')
        
        plt.tight_layout()
        
        output_path = self.results_dir / 'confusion_matrices' / f'confusion_matrix_{config_name}.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"Saved confusion matrix to {output_path}")
        
        return output_path
    
    def plot_accuracy_comparison(self, all_results, output_path=None):
        """
        Plot accuracy comparison across all configurations
        
        Args:
            all_results: Dictionary of results for each configuration
            output_path: Path to save the plot
        """
        configs = list(all_results.keys())
        accuracies = [all_results[c]['metrics']['accuracy'] for c in configs]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(configs)))
        
        bars = ax.bar(configs, accuracies, color=colors)
        
        ax.set_xlabel('Configuration')
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy Comparison Across Configurations')
        ax.set_ylim([0, 1])
        ax.tick_params(axis='x', rotation=45)
        
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = self.results_dir / 'figures' / 'accuracy_comparison.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved accuracy comparison to {output_path}")
        
        return output_path
    
    def plot_far_frr_curves(self, positive_scores, negative_scores, method='euclidean', output_path=None):
        """
        Plot FAR vs FRR curves (ROC-like)
        
        Args:
            positive_scores: Similarity scores for same-person pairs
            negative_scores: Similarity scores for different-person pairs
            method: 'euclidean' or 'cosine'
            output_path: Path to save the plot
        """
        if method == 'euclidean':
            thresholds = np.linspace(max(min(positive_scores), min(negative_scores)),
                                    max(max(positive_scores), max(negative_scores)), 100)
            
            far_list = []
            frr_list = []
            
            for threshold in thresholds:
                far = np.mean(negative_scores <= threshold)
                frr = np.mean(positive_scores > threshold)
                far_list.append(far)
                frr_list.append(frr)
            
            far_list = np.array(far_list)
            frr_list = np.array(frr_list)
            
            eer_idx = np.argmin(np.abs(far_list - frr_list))
            eer = (far_list[eer_idx] + frr_list[eer_idx]) / 2
            eer_threshold = thresholds[eer_idx]
            
        else:
            thresholds = np.linspace(0, 1, 100)
            
            far_list = []
            frr_list = []
            
            for threshold in thresholds:
                far = np.mean(negative_scores >= threshold)
                frr = np.mean(positive_scores < threshold)
                far_list.append(far)
                frr_list.append(frr)
            
            far_list = np.array(far_list)
            frr_list = np.array(frr_list)
            
            eer_idx = np.argmin(np.abs(far_list - frr_list))
            eer = (far_list[eer_idx] + frr_list[eer_idx]) / 2
            eer_threshold = thresholds[eer_idx]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(thresholds, far_list, 'r-', linewidth=2, label='FAR (False Accept Rate)')
        ax.plot(thresholds, frr_list, 'b-', linewidth=2, label='FRR (False Reject Rate)')
        ax.axvline(eer_threshold, color='g', linestyle='--', label=f'EER Threshold = {eer_threshold:.3f}')
        ax.scatter([eer_threshold], [eer], color='g', s=100, zorder=5, label=f'EER = {eer:.3f}')
        
        ax.set_xlabel('Threshold')
        ax.set_ylabel('Error Rate')
        ax.set_title(f'FAR vs FRR Curves ({method.capitalize()})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = self.results_dir / 'figures' / f'far_frr_{method}.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved FAR/FRR curves to {output_path}")
        
        return {'eer': eer, 'eer_threshold': eer_threshold, 'thresholds': thresholds,
                'far': far_list, 'frr': frr_list, 'path': output_path}
    
    def plot_similarity_distribution(self, positive_scores, negative_scores, method='euclidean', output_path=None):
        """
        Plot distribution of similarity scores for same vs different persons
        
        Args:
            positive_scores: Scores for same-person pairs
            negative_scores: Scores for different-person pairs
            method: 'euclidean' or 'cosine'
            output_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(positive_scores, bins=30, alpha=0.5, label='Same Person', color='green')
        ax.hist(negative_scores, bins=30, alpha=0.5, label='Different Persons', color='red')
        
        ax.set_xlabel('Similarity Score' if method == 'cosine' else 'Distance')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Similarity Distribution ({method.capitalize()})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = self.results_dir / 'figures' / f'similarity_distribution_{method}.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved similarity distribution to {output_path}")
        
        return output_path
    
    def plot_all_metrics_comparison(self, all_results, output_path=None):
        """
        Plot comparison of all metrics across configurations
        
        Args:
            all_results: Dictionary of results for each configuration
            output_path: Path to save the plot
        """
        configs = list(all_results.keys())
        
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics_to_plot):
            values = [all_results[c]['metrics'].get(metric, 0) for c in configs]
            
            bars = axes[idx].bar(configs, values, color=plt.cm.viridis(np.linspace(0, 1, len(configs))))
            axes[idx].set_ylabel(metric.replace('_', ' ').title())
            axes[idx].set_title(f'{metric.replace("_", " ").title()} Comparison')
            axes[idx].set_ylim([0, 1])
            axes[idx].tick_params(axis='x', rotation=45)
            
            for bar, val in zip(bars, values):
                height = bar.get_height()
                axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                             f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = self.results_dir / 'figures' / 'all_metrics_comparison.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved all metrics comparison to {output_path}")
        
        return output_path
    
    def save_metrics_json(self, all_results, output_path=None):
        """Save all metrics to JSON file"""
        if output_path is None:
            output_path = self.results_dir / 'metrics' / 'all_metrics.json'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        serializable_results = {}
        for config, data in all_results.items():
            serializable_results[config] = {
                'metrics': data['metrics'],
                'accuracy': data['metrics']['accuracy']
            }
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Saved metrics to {output_path}")
        
        return output_path
    
    def generate_evaluation_report(self, all_results, positive_scores=None, negative_scores=None):
        """
        Generate comprehensive evaluation report with all plots and metrics
        
        Args:
            all_results: Dictionary of results for each configuration
            positive_scores: Similarity scores for same-person pairs
            negative_scores: Similarity scores for different-person pairs
        
        Returns:
            report_path: Path to the generated report
        """
        print("\n" + "="*60)
        print("GENERATING EVALUATION REPORT")
        print("="*60)
        
        for config_name, data in all_results.items():
            self.plot_confusion_matrix(
                data['y_test'],
                data['y_pred'],
                data.get('label_encoder', {}),
                config_name
            )
        
        self.plot_accuracy_comparison(all_results)
        self.plot_all_metrics_comparison(all_results)
        self.save_metrics_json(all_results)
        
        if positive_scores is not None and negative_scores is not None:
            for method in ['euclidean', 'cosine']:
                self.plot_far_frr_curves(positive_scores.get(method, []),
                                        negative_scores.get(method, []), method)
                self.plot_similarity_distribution(positive_scores.get(method, []),
                                                 negative_scores.get(method, []), method)
        
        print("\n" + "="*60)
        print("EVALUATION REPORT GENERATED SUCCESSFULLY")
        print("="*60)
        
        summary = {}
        for config_name, data in all_results.items():
            summary[config_name] = data['metrics']
        
        return summary


def compute_pair_similarities(X, y, method='euclidean', max_pairs=10000):
    """
    Compute similarity scores for positive (same person) and negative (different person) pairs
    
    Args:
        X: Feature matrix
        y: Labels
        method: Similarity method
        max_pairs: Maximum number of pairs to sample
    
    Returns:
        positive_scores: Scores for same-person pairs
        negative_scores: Scores for different-person pairs
    """
    n = len(X)
    n_pairs = (n * (n - 1)) // 2
    
    print(f"Computing {n_pairs} pairs... (will sample if > {max_pairs})")
    
    if n_pairs > max_pairs:
        sample_size = max_pairs // 2
        
        same_pairs = []
        diff_pairs = []
        
        for i in range(n):
            for j in range(i + 1, n):
                if y[i] == y[j] and len(same_pairs) < sample_size:
                    same_pairs.append((i, j))
                elif y[i] != y[j] and len(diff_pairs) < sample_size:
                    diff_pairs.append((i, j))
                if len(same_pairs) >= sample_size and len(diff_pairs) >= sample_size:
                    break
            if len(same_pairs) >= sample_size and len(diff_pairs) >= sample_size:
                break
        
        positive_scores = []
        negative_scores = []
        
        for i, j in same_pairs:
            if method == 'euclidean':
                score = np.linalg.norm(X[i] - X[j])
            else:
                dot = np.dot(X[i], X[j])
                norm = np.linalg.norm(X[i]) * np.linalg.norm(X[j])
                score = dot / norm if norm > 0 else 0
            positive_scores.append(score)
        
        for i, j in diff_pairs:
            if method == 'euclidean':
                score = np.linalg.norm(X[i] - X[j])
            else:
                dot = np.dot(X[i], X[j])
                norm = np.linalg.norm(X[i]) * np.linalg.norm(X[j])
                score = dot / norm if norm > 0 else 0
            negative_scores.append(score)
    else:
        positive_scores = []
        negative_scores = []
        
        for i in range(n):
            for j in range(i + 1, n):
                if method == 'euclidean':
                    score = np.linalg.norm(X[i] - X[j])
                else:
                    dot = np.dot(X[i], X[j])
                    norm = np.linalg.norm(X[i]) * np.linalg.norm(X[j])
                    score = dot / norm if norm > 0 else 0
                
                if y[i] == y[j]:
                    positive_scores.append(score)
                else:
                    negative_scores.append(score)
    
    print(f"Computed {len(positive_scores)} same-person and {len(negative_scores)} different-person pairs")
    
    return np.array(positive_scores), np.array(negative_scores)


if __name__ == "__main__":
    evaluator = FaceRecognitionEvaluator('./results')
    print("FaceRecognitionEvaluator initialized successfully")
