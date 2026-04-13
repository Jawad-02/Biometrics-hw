"""
Face Detection Module using Haar Cascade
"""

import cv2
import numpy as np
from pathlib import Path


class FaceDetector:
    """Face detector using Haar Cascade Classifier"""
    
    def __init__(self, cascade_path=None):
        """Initialize the face detector with Haar Cascade"""
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise ValueError(f"Could not load Haar Cascade from {cascade_path}")
    
    def detect_faces(self, image, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
        """
        Detect faces in an image
        
        Args:
            image: Input image (numpy array or path)
            scale_factor: Scale factor for multi-scale detection
            min_neighbors: Minimum neighbors for detection
            min_size: Minimum face size
        
        Returns:
            faces: List of face bounding boxes [(x, y, w, h), ...]
        """
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                return []
        else:
            img = image.copy()
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        
        return faces
    
    def extract_face(self, image, face_box=None, padding=0.1):
        """
        Extract and crop the face region from an image
        
        Args:
            image: Input image
            face_box: Optional face bounding box (x, y, w, h)
            padding: Padding ratio around the face
        
        Returns:
            face_region: Cropped face image, or None if no face detected
            face_box: The bounding box used
        """
        if isinstance(image, (str, Path)):
            img = cv2.imread(str(image))
            if img is None:
                return None, None
        else:
            img = image.copy()
        
        if face_box is None:
            faces = self.detect_faces(img)
            if len(faces) == 0:
                return None, None
            x, y, w, h = faces[0]
        else:
            x, y, w, h = face_box
        
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img.shape[1], x + w + pad_w)
        y2 = min(img.shape[0], y + h + pad_h)
        
        face_region = img[y1:y2, x1:x2]
        
        return face_region, (x1, y1, x2 - x1, y2 - y1)
    

if __name__ == "__main__":
    detector = FaceDetector()
    print("Face Detector initialized successfully")
