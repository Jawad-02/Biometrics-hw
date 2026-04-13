"""
Data Loader Module - Downloads and loads LFW dataset from Kaggle
"""

import kagglehub
import os
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from collections import defaultdict
import cv2


def download_dataset(data_dir):
    """Download LFW dataset from Kaggle using kagglehub"""
    print("Downloading LFW dataset from Kaggle...")
    
    try:
        path = kagglehub.dataset_download("jessicali9530/lfw-dataset")
        print(f"Dataset downloaded to: {path}")
        return path
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None


def load_dataset(data_dir, min_faces_per_person=5, max_persons=160, max_images_per_person=10):
    """
    Load images from the LFW dataset
    
    Args:
        data_dir: Path to the dataset
        min_faces_per_person: Minimum number of images per person to include
        max_persons: Maximum number of persons to include (for faster processing)
        max_images_per_person: Maximum images per person to include
    
    Returns:
        images: List of face images (numpy arrays)
        labels: List of person labels
        label_encoder: Dictionary mapping labels to indices
    """
    print("Loading dataset...")
    
    person_images = defaultdict(list)
    
    if isinstance(data_dir, str):
        data_path = Path(data_dir)
    else:
        data_path = data_dir
    
    if not data_path.exists():
        print(f"Dataset not found at {data_path}")
        return None, None, None
    
    lfw_dir = data_path
    
    potential_subdirs = ['lfw-deepfunneled', 'lfw', 'images']
    images_base = None
    for subdir in potential_subdirs:
        candidate = lfw_dir / subdir / subdir
        if candidate.exists():
            images_base = candidate
            break
        candidate2 = lfw_dir / subdir
        if candidate2.exists() and any(candidate2.iterdir()):
            images_base = candidate2
            break
    
    if images_base is None:
        if lfw_dir.is_dir():
            first_item = next((lfw_dir / item for item in os.listdir(lfw_dir) if (lfw_dir / item).is_dir()), None)
            if first_item and (first_item / next(os.listdir(first_item))).is_dir():
                images_base = lfw_dir
            else:
                images_base = lfw_dir
        else:
            images_base = lfw_dir
    
    for person_name in os.listdir(images_base):
        person_dir = images_base / person_name
        if person_dir.is_dir():
            for img_file in os.listdir(person_dir):
                if img_file.endswith('.jpg'):
                    img_path = person_dir / img_file
                    person_images[person_name].append(img_path)
    
    filtered_persons = {
        name: paths for name, paths in person_images.items()
        if len(paths) >= min_faces_per_person
    }
    
    filtered_persons = dict(sorted(filtered_persons.items(), key=lambda x: len(x[1]), reverse=True)[:max_persons])
    
    print(f"Found {len(person_images)} persons total")
    print(f"Persons with >= {min_faces_per_person} images: {len(filtered_persons)}")
    
    label_encoder = {name: idx for idx, name in enumerate(sorted(filtered_persons.keys()))}
    
    images = []
    labels = []
    image_paths = []
    
    for person_name, img_paths in filtered_persons.items():
        selected_paths = img_paths[:max_images_per_person]
        for img_path in selected_paths:
            images.append(str(img_path))
            labels.append(label_encoder[person_name])
            image_paths.append(img_path)
    
    print(f"Total images loaded: {len(images)}")
    
    return images, labels, label_encoder


def get_dataset_statistics(labels, label_encoder):
    """Get dataset statistics"""
    from collections import Counter
    
    label_counts = Counter(labels)
    
    stats = {
        'num_persons': len(label_encoder),
        'total_images': len(labels),
        'min_images_per_person': min(label_counts.values()),
        'max_images_per_person': max(label_counts.values()),
        'avg_images_per_person': np.mean(list(label_counts.values())),
    }
    
    return stats


if __name__ == "__main__":
    data_dir = Path(__file__).parent.parent / "data"
    data_path = download_dataset(data_dir)
    
    if data_path:
        images, labels, label_encoder = load_dataset(data_path, min_faces_per_person=5)
        if images:
            stats = get_dataset_statistics(labels, label_encoder)
            print("\nDataset Statistics:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
