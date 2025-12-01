"""
Face Detector using ACF + CNN

Main detector class that:
1. Extracts ACF features from images
2. Passes ACF features through CNN
3. Performs sliding window detection with ACF
"""
import pickle
import numpy as np
import cv2
import torch
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from tqdm import tqdm

from models.acf_cnn_model import ACF_CNN
from models.acf_features import extract_acf_features


class ACF_FaceDetector:
    """
    Face detector using ACF + CNN.
    
    Handles:
        - ACF feature extraction
        - Data preparation
        - Model training
        - Face detection (sliding window + multi-scale with ACF)
        - Model save/load
    """
    
    def __init__(self, window_size=(64, 64)):
        """
        Initialize ACF face detector.
        
        Args:
            window_size: Detection window size (width, height)
        """
        self.window_size = window_size
        self.model = ACF_CNN(in_channels=10, num_classes=2)
        self.trained = False
    
    def _rgb_to_acf(self, image_rgb):
        """
        Convert RGB image to ACF features.
        
        Args:
            image_rgb: RGB image (H, W, 3) in range [0, 255]
            
        Returns:
            acf: ACF features (10, H, W) in range [0, 1]
        """
        # Extract ACF features (H, W, 10)
        acf_hwc = extract_acf_features(image_rgb)
        
        # Convert HWC to CHW
        acf_chw = np.transpose(acf_hwc, (2, 0, 1))
        
        return acf_chw
    
    def _prepare_acf_data(self, X_rgb, show_progress=True):
        """
        Convert RGB images to ACF features.
        
        Args:
            X_rgb: RGB images (N, 3, H, W) in range [0, 1]
            show_progress: Show progress bar
            
        Returns:
            X_acf: ACF features (N, 10, H, W)
        """
        N = len(X_rgb)
        _, _, H, W = X_rgb.shape
        
        X_acf = np.zeros((N, 10, H, W), dtype=np.float32)
        
        iterator = tqdm(range(N), desc="Extracting ACF") if show_progress else range(N)
        
        for i in iterator:
            # Convert CHW to HWC and scale to [0, 255]
            img_hwc = np.transpose(X_rgb[i], (1, 2, 0))
            img_hwc = (img_hwc * 255).astype(np.uint8)
            
            # Extract ACF features
            X_acf[i] = self._rgb_to_acf(img_hwc)
        
        return X_acf
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              batch_size=32, epochs=20, learning_rate=0.001, weight_decay=0.0001):
        """
        Train the ACF + CNN face detector.
        
        Args:
            X_train: Training images (N, 3, H, W) as numpy array (RGB, [0, 1])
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
        print("Training ACF + CNN Face Detector")
        print("="*80)
        print(f"\nTraining samples: {len(X_train)}")
        print(f"  Positive (faces): {(y_train == 1).sum()}")
        print(f"  Negative (non-faces): {(y_train == 0).sum()}")
        
        if X_val is not None:
            print(f"\nValidation samples: {len(X_val)}")
            print(f"  Positive (faces): {(y_val == 1).sum()}")
            print(f"  Negative (non-faces): {(y_val == 0).sum()}")
        
        # Convert RGB to ACF features
        print("\nConverting training data to ACF features...")
        X_train_acf = self._prepare_acf_data(X_train, show_progress=True)
        
        # Create data loaders
        X_train_tensor = torch.from_numpy(X_train_acf).float()
        y_train_tensor = torch.from_numpy(y_train).long()
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_loader = None
        if X_val is not None:
            print("Converting validation data to ACF features...")
            X_val_acf = self._prepare_acf_data(X_val, show_progress=True)
            
            X_val_tensor = torch.from_numpy(X_val_acf).float()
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
        Detect faces in an image using multi-scale sliding window with ACF.
        
        Args:
            image: Input image (BGR format from OpenCV)
            scales: List of image scales to try
            stride: Sliding window stride
            score_threshold: Minimum confidence score
            nms_threshold: NMS IoU threshold
            batch_size: Batch size for inference
            
        Returns:
            boxes: List of [x, y, w, h] bounding boxes
            scores: List of confidence scores
        """
        if not self.trained:
            raise RuntimeError("Model not trained! Train or load a model first.")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        self.model.eval()
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        all_boxes = []
        all_scores = []
        
        # Multi-scale detection
        for scale in scales:
            # Resize image
            if scale != 1.0:
                new_size = (int(image.shape[1] * scale), int(image.shape[0] * scale))
                scaled_image = cv2.resize(image_rgb, new_size)
            else:
                scaled_image = image_rgb.copy()
            
            h, w = scaled_image.shape[:2]
            win_h, win_w = self.window_size
            
            # Extract ACF features for the entire image
            acf_features = extract_acf_features(scaled_image)  # (H, W, 10)
            
            # Sliding window
            windows = []
            positions = []
            
            for y in range(0, h - win_h + 1, stride):
                for x in range(0, w - win_w + 1, stride):
                    # Extract ACF window
                    acf_window = acf_features[y:y+win_h, x:x+win_w, :]  # (win_h, win_w, 10)
                    
                    # Convert HWC to CHW
                    acf_window_chw = np.transpose(acf_window, (2, 0, 1))  # (10, win_h, win_w)
                    
                    windows.append(acf_window_chw)
                    positions.append((x, y))
            
            if len(windows) == 0:
                continue
            
            # Batch prediction
            windows = np.array(windows, dtype=np.float32)
            
            with torch.no_grad():
                batch_scores = []
                for i in range(0, len(windows), batch_size):
                    batch = torch.from_numpy(windows[i:i+batch_size]).float().to(device)
                    outputs = self.model(batch)
                    probs = torch.softmax(outputs, dim=1)
                    face_scores = probs[:, 1].cpu().numpy()
                    batch_scores.append(face_scores)
                
                scores = np.concatenate(batch_scores)
            
            # Filter by threshold
            for (x, y), score in zip(positions, scores):
                if score >= score_threshold:
                    # Scale back to original image
                    orig_x = int(x / scale)
                    orig_y = int(y / scale)
                    orig_w = int(win_w / scale)
                    orig_h = int(win_h / scale)
                    
                    all_boxes.append([orig_x, orig_y, orig_w, orig_h])
                    all_scores.append(float(score))
        
        # Apply NMS
        if len(all_boxes) > 0:
            keep = self._nms(all_boxes, all_scores, nms_threshold)
            final_boxes = [all_boxes[i] for i in keep]
            final_scores = [all_scores[i] for i in keep]
        else:
            final_boxes = []
            final_scores = []
        
        return final_boxes, final_scores
    
    def _nms(self, boxes, scores, threshold):
        """Non-Maximum Suppression."""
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
        
        print(f"ACF Detector saved to {filepath}")
    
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
        self.model = ACF_CNN(in_channels=10, num_classes=2)
        self.model.load(str(model_path))
        
        print(f"ACF Detector loaded from {filepath}")
