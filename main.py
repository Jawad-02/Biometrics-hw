"""
Main Entry Point for Face Recognition Pipeline
"""

import sys
import os
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt


project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_loader import download_dataset, load_dataset, get_dataset_statistics
from src.face_detector import FaceDetector
from src.preprocessor import ImagePreprocessor, create_preprocessing_comparison
from src.feature_extractor import FeatureExtractor, visualize_lbp, visualize_histogram
from src.classifier import train_and_evaluate
from src.evaluator import FaceRecognitionEvaluator, compute_pair_similarities


def create_detection_samples(images, output_dir, num_samples=15):
    """Create detection sample visualizations"""
    detector = FaceDetector()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    indices = np.random.choice(len(images), min(num_samples, len(images)), replace=False)
        
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices[:15]):
        img_path = images[idx]
        img = cv2.imread(str(img_path))
        
        if img is not None:
            faces = detector.detect_faces(img)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img_rgb)
            axes[i].set_title(f'Sample {i+1}', fontsize=8)
            axes[i].axis('off')
    
    plt.suptitle('Face Detection Samples from LFW Dataset', fontsize=14)
    plt.tight_layout()
    
    output_file = output_path / 'detection_samples_grid.png'
    plt.savefig(output_file, dpi=100, bbox_inches='tight')
    plt.close()
    
    print(f"Saved detection samples to {output_file}")
    
    return output_file


def main():
    """Main execution function"""
    
    print("="*70)
    print("FACE RECOGNITION PIPELINE - ROBUST FACE RECOGNITION WITH FEATURE ENGINEERING")
    print("="*70)
    
    project_root = Path(__file__).parent
    data_dir = project_root / "data"
    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[STEP 0] DATASET DOWNLOAD")
    print("-"*70)
    
    dataset_path = download_dataset(str(data_dir))
    
    if dataset_path is None:
        print("ERROR: Could not download dataset. Please download manually from:")
        print("https://www.kaggle.com/datasets/jessicali9530/lfw-dataset")
        print("and extract to the 'data' directory")
        return
    
    print(f"\nDataset path: {dataset_path}")
    dataset_base = Path(dataset_path)
    
    print("\n[STEP 1] LOADING DATASET")
    print("-"*70)
    
    images, labels, label_encoder = load_dataset(
        str(dataset_base),
        min_faces_per_person=30,
        max_persons=20,
        max_images_per_person=40
    )
    
    if images is None:
        print("ERROR: Could not load dataset")
        return
    
    stats = get_dataset_statistics(labels, label_encoder)
    print(f"\nDataset Statistics:")
    print(f"  - Number of persons: {stats['num_persons']}")
    print(f"  - Total images: {stats['total_images']}")
    print(f"  - Min images/person: {stats['min_images_per_person']}")
    print(f"  - Max images/person: {stats['max_images_per_person']}")
    print(f"  - Avg images/person: {stats['avg_images_per_person']:.2f}")
    
    print("\n[STEP 2] CREATING DETECTION SAMPLES")
    print("-"*70)
    create_detection_samples(images, results_dir / "detection_samples", num_samples=15)
    
    print("\n[STEP 2.5] GENERATING VISUALIZATIONS")
    print("-"*70)
    
    sample_image = images[0]
    
    create_preprocessing_comparison(
        sample_image,
        results_dir / "figures" / "preprocessing_comparison.png"
    )
    
    visualize_lbp(
        sample_image,
        results_dir / "figures" / "lbp_visualization.png"
    )
    
    visualize_histogram(
        sample_image,
        results_dir / "figures" / "histogram_visualization.png"
    )
    
    print("\n[STEP 3] PROCESSING IMAGES")
    print("-"*70)
    
    detector = FaceDetector()
    preprocessor = ImagePreprocessor(target_size=(64, 64))
    
    processed_images = []
    valid_labels = []
    
    print("Processing images...")
    for idx, (img_path, label) in enumerate(zip(images, labels)):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        face, _ = detector.extract_face(img)
        if face is not None:
            processed = preprocessor.preprocess(face)
            processed_images.append(processed)
            valid_labels.append(label)
        
        if (idx + 1) % 200 == 0:
            print(f"Processed {idx + 1}/{len(images)} images...")
    
    processed_images = np.array(processed_images)
    valid_labels = np.array(valid_labels)
    
    print(f"\nSuccessfully processed: {len(processed_images)}/{len(images)} images")
    
    print("\n[STEP 4] EXTRACTING FEATURES")
    print("-"*70)
    
    extractor = FeatureExtractor(lbp_radius=1, lbp_neighbors=8, n_bins=256)
    evaluator = FaceRecognitionEvaluator(str(results_dir))
    
    features_lbp = extractor.extract_batch(processed_images, feature_type='lbp')
    features_hist = extractor.extract_batch(processed_images, feature_type='histogram')
    
    print(f"LBP features shape: {features_lbp.shape}")
    print(f"Histogram features shape: {features_hist.shape}")
    
    print("\n[STEP 5] RUNNING EXPERIMENTS")
    print("-"*70)
    
    all_results = {}
    
    for feature_name, features in [('lbp', features_lbp), ('histogram', features_hist)]:
        print(f"\n{feature_name.upper()} Features:")
        
        results = train_and_evaluate(
            features, valid_labels,
            k_values=[3, 5],
            test_size=0.3,
            random_state=42
        )
        
        for config_name, result in results.items():
            full_name = f"{feature_name}_{config_name}"
            result['metrics'] = evaluator.compute_classification_metrics(
                result['y_test'], result['y_pred']
            )
            result['label_encoder'] = label_encoder
            all_results[full_name] = result
            print(f"  {full_name}: Accuracy = {result['metrics']['accuracy']:.4f}")
    
    print("\n[STEP 6] COMPUTING SIMILARITY SCORES")
    print("-"*70)
    
    positive_scores = {}
    negative_scores = {}
    
    for method in ['euclidean', 'cosine']:
        pos, neg = compute_pair_similarities(features_lbp, valid_labels, method=method)
        positive_scores[method] = pos
        negative_scores[method] = neg
        print(f"{method.capitalize()}: {len(pos)} same-person pairs, {len(neg)} different-person pairs")
    
    print("\n[STEP 7] GENERATING EVALUATION REPORTS")
    print("-"*70)
    
    evaluator.generate_evaluation_report(all_results, positive_scores, negative_scores)
    
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    
    for config, metrics in all_results.items():
        print(f"\n{config}:")
        print(f"  Accuracy:  {metrics['metrics']['accuracy']:.4f}")
        print(f"  Precision: {metrics['metrics']['precision']:.4f}")
        print(f"  Recall:    {metrics['metrics']['recall']:.4f}")
        print(f"  F1-Score:  {metrics['metrics']['f1_score']:.4f}")
        print(f"  R²:        {metrics['metrics']['r2_score']:.4f}")
    
    print("\n" + "="*70)
    print("PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
    print("="*70)
    
    print("\nResults saved to:")
    print(f"  - {results_dir / 'confusion_matrices'}")
    print(f"  - {results_dir / 'detection_samples'}")
    print(f"  - {results_dir / 'figures'}")
    print(f"  - {results_dir / 'metrics'}")
    
    return all_results


if __name__ == "__main__":
    main()
