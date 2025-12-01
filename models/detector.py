"""
Face Detector using SmallCNN
Main detector class that handles training and inference.
"""
import pickle
import numpy as np
import cv2
import torch
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from models.cnn_model import SmallCNN


class FaceDetector:
    """
    Face detector using SmallCNN.
    
    Handles:
        - Data preparation
        - Model training
        - Face detection (sliding window + multi-scale)
        - Model save/load
    """
    
    def __init__(self, window_size=(64, 64)):
        """
        Initialize face detector.
        
        Args:
            window_size: Detection window size (width, height)
        """
        self.window_size = window_size
        self.model = SmallCNN(in_channels=3, num_classes=2)
        self.trained = False
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              batch_size=32, epochs=15, learning_rate=0.0001, weight_decay=0.00001):
        """
        Train the face detector.
        
        Args:
            X_train: Training images (N, 3, H, W) as numpy array
            y_train: Training labels (N,) as numpy array (0=non-face, 1=face)
            X_val: Validation images (optional)
            y_val: Validation labels (optional)
            batch_size: Batch size
            epochs: Number of training epochs
            learning_rate: Learning rate
            weight_decay: L2 regularization
            
        Returns:
            Training history dictionary
        """
        print("\n" + "="*80)
        print("Training SmallCNN Face Detector")
        print("="*80)
        print(f"\nTraining samples: {len(X_train)}")
        print(f"  Positive (faces): {(y_train == 1).sum()}")
        print(f"  Negative (non-faces): {(y_train == 0).sum()}")
        
        if X_val is not None:
            print(f"\nValidation samples: {len(X_val)}")
            print(f"  Positive (faces): {(y_val == 1).sum()}")
            print(f"  Negative (non-faces): {(y_val == 0).sum()}")
        
        # Create data loaders
        X_train_tensor = torch.from_numpy(X_train).float()
        y_train_tensor = torch.from_numpy(y_train).long()
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_loader = None
        if X_val is not None:
            X_val_tensor = torch.from_numpy(X_val).float()
            y_val_tensor = torch.from_numpy(y_val).long()
            val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Train model
        history = self.model.train_model(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        
        self.trained = True
        print("\n" + "="*80)
        print("Training Complete!")
        print("="*80)
        
        return history
    
    def detect_faces(self, image, scales=[0.5, 0.75, 1.0, 1.25, 1.5], 
                    stride=8, score_threshold=0.5, nms_threshold=0.3, batch_size=64):
        """
        Detect faces in an image using multi-scale sliding window.
        
        Args:
            image: Input image (BGR format)
            scales: List of scales for image pyramid
            stride: Sliding window stride
            score_threshold: Minimum confidence score
            nms_threshold: NMS IoU threshold
            batch_size: Batch size for inference
            
        Returns:
            List of detections: [(x, y, w, h, score), ...]
        """
        if not self.trained:
            raise ValueError("Model must be trained before detection")
        
        all_boxes = []
        all_scores = []
        
        # Multi-scale detection
        for scale in scales:
            # Resize image
            scaled_h = int(image.shape[0] * scale)
            scaled_w = int(image.shape[1] * scale)
            scaled_img = cv2.resize(image, (scaled_w, scaled_h))
            
            h, w = scaled_img.shape[:2]
            win_w, win_h = self.window_size
            
            if h < win_h or w < win_w:
                continue
            
            # Generate sliding windows
            windows = []
            for y in range(0, h - win_h + 1, stride):
                for x in range(0, w - win_w + 1, stride):
                    windows.append((x, y, win_w, win_h))
            
            if len(windows) == 0:
                continue
            
            # Extract crops and predict in batches
            for i in range(0, len(windows), batch_size):
                batch_windows = windows[i:i + batch_size]
                batch_crops = []
                
                for (x, y, w, h) in batch_windows:
                    crop = self._extract_crop(scaled_img, x, y, w, h)
                    batch_crops.append(crop)
                
                # Predict
                crops_array = np.array(batch_crops, dtype=np.float32)
                scores = self.model.predict(crops_array)
                
                # Collect detections above threshold
                for (x, y, w, h), score in zip(batch_windows, scores):
                    if score > score_threshold:
                        # Scale back to original image coordinates
                        orig_x = int(x / scale)
                        orig_y = int(y / scale)
                        orig_w = int(w / scale)
                        orig_h = int(h / scale)
                        
                        all_boxes.append([orig_x, orig_y, orig_w, orig_h])
                        all_scores.append(float(score))
        
        if len(all_boxes) == 0:
            return []
        
        # Apply Non-Maximum Suppression
        keep_indices = self._nms(all_boxes, all_scores, nms_threshold)
        
        detections = []
        for idx in keep_indices:
            box = all_boxes[idx]
            score = all_scores[idx]
            detections.append((*box, score))
        
        return detections
    
    def _extract_crop(self, image, x, y, w, h):
        """
        Extract and preprocess image crop for CNN.
        
        Args:
            image: BGR image
            x, y, w, h: Crop coordinates
            
        Returns:
            Preprocessed crop (3, H, W) as numpy array
        """
        # Extract crop
        crop = image[y:y+h, x:x+w]
        
        # Resize to window size
        crop = cv2.resize(crop, self.window_size)
        
        # BGR to RGB
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        crop = crop.astype(np.float32) / 255.0
        
        # HWC to CHW
        crop = np.transpose(crop, (2, 0, 1))
        
        return crop
    
    def _nms(self, boxes, scores, threshold):
        """
        Non-Maximum Suppression.
        
        Args:
            boxes: List of [x, y, w, h]
            scores: List of confidence scores
            threshold: IoU threshold
            
        Returns:
            List of kept indices
        """
        if len(boxes) == 0:
            return []
        
        boxes = np.array(boxes)
        scores = np.array(scores)
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        areas = boxes[:, 2] * boxes[:, 3]
        
        order = scores.argsort()[::-1]
        keep = []
        
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            
            inds = np.where(iou <= threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def save(self, filepath):
        """
        Save detector model.
        
        Args:
            filepath: Path to save model
        """
        data = {
            'window_size': self.window_size,
            'trained': self.trained,
        }
        
        # Save metadata
        metadata_path = Path(filepath).with_suffix('.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(data, f)
        
        # Save model weights
        model_path = Path(filepath).with_suffix('.pth')
        self.model.save(str(model_path))
        
        print(f"Detector saved to {filepath}")
    
    def load(self, filepath):
        """
        Load detector model.
        
        Args:
            filepath: Path to model file
        """
        # Load metadata
        metadata_path = Path(filepath).with_suffix('.pkl')
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
        
        self.window_size = data['window_size']
        self.trained = data['trained']
        
        # Load model weights
        model_path = Path(filepath).with_suffix('.pth')
        self.model = SmallCNN(in_channels=3, num_classes=2)
        self.model.load(str(model_path))
        
        print(f"Detector loaded from {filepath}")
