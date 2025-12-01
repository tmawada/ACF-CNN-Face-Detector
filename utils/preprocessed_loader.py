"""
Data loader for preprocessed face crops.

This module provides functions to load preprocessed face crops
directly for training, which is more efficient than extracting
crops on-the-fly.
"""
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import random


def load_preprocessed_dataset(positive_dir, negative_dir, max_positives=None, 
                              max_negatives=None, balance_classes=True, shuffle=True, target_size=(64, 64)):
    """
    Load preprocessed face crops from directories.
    
    Args:
        positive_dir: Directory containing positive samples (faces)
        negative_dir: Directory containing negative samples (non-faces)
        max_positives: Maximum positive samples to load (None for all)
        max_negatives: Maximum negative samples to load (None for all)
        balance_classes: If True, balance positive/negative samples
        shuffle: If True, shuffle the data
        target_size: Target size (width, height) for resizing all images
        
    Returns:
        X: Image data (N, 3, H, W) normalized to [0, 1]
        y: Labels (N,) - 0 for non-face, 1 for face
    """
    print("Loading preprocessed dataset...")
    
    # Load positive samples
    positive_dir = Path(positive_dir)
    positive_files = list(positive_dir.glob('**/*.jpg'))
    
    if max_positives:
        positive_files = positive_files[:max_positives]
    
    print(f"Loading {len(positive_files)} positive samples...")
    X_pos = []
    for img_path in tqdm(positive_files, desc="Loading faces"):
        img = load_and_preprocess_image(img_path, target_size=target_size)
        if img is not None:
            X_pos.append(img)
    
    # Load negative samples
    negative_dir = Path(negative_dir)
    negative_files = list(negative_dir.glob('**/*.jpg'))
    
    # Balance classes if requested
    if balance_classes:
        num_negatives = len(X_pos)
    else:
        num_negatives = len(negative_files)
    
    if max_negatives:
        num_negatives = min(num_negatives, max_negatives)
    
    # Sample negatives
    if len(negative_files) > num_negatives:
        negative_files = random.sample(negative_files, num_negatives)
    else:
        negative_files = negative_files[:num_negatives]
    
    print(f"Loading {len(negative_files)} negative samples...")
    X_neg = []
    for img_path in tqdm(negative_files, desc="Loading non-faces"):
        img = load_and_preprocess_image(img_path, target_size=target_size)
        if img is not None:
            X_neg.append(img)
    
    # Combine data
    X = np.array(X_pos + X_neg, dtype=np.float32)
    y = np.array([1] * len(X_pos) + [0] * len(X_neg), dtype=np.int64)
    
    # Shuffle
    if shuffle:
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]
    
    print(f"\nDataset loaded:")
    print(f"  Total samples: {len(X)}")
    print(f"  Positive (faces): {(y == 1).sum()}")
    print(f"  Negative (non-faces): {(y == 0).sum()}")
    print(f"  Shape: {X.shape}")
    
    return X, y


def load_and_preprocess_image(image_path, target_size=(64, 64)):
    """
    Load and preprocess a single image.
    
    Args:
        image_path: Path to image file
        target_size: Target size (width, height) for resizing
        
    Returns:
        Preprocessed image (3, H, W) normalized to [0, 1], or None if failed
    """
    try:
        # Load image
        img = cv2.imread(str(image_path))
        
        if img is None:
            return None
        
        # Resize to target size (ensures uniform dimensions)
        img = cv2.resize(img, target_size)
        
        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize
        img = img.astype(np.float32) / 255.0
        
        # HWC to CHW
        img = np.transpose(img, (2, 0, 1))
        
        return img
    except Exception as e:
        return None


def augment_data(X, y, augmentation_factor=2):
    """
    Apply data augmentation to increase dataset size.
    
    Args:
        X: Image data (N, 3, H, W)
        y: Labels (N,)
        augmentation_factor: How many times to augment each sample
        
    Returns:
        X_aug: Augmented images
        y_aug: Augmented labels
    """
    print(f"\nApplying data augmentation (factor={augmentation_factor})...")
    
    X_aug = [X]
    y_aug = [y]
    
    for i in range(augmentation_factor - 1):
        X_augmented = []
        
        for img in tqdm(X, desc=f"Augmentation {i+1}/{augmentation_factor-1}"):
            # Convert CHW to HWC for cv2 operations
            img_hwc = np.transpose(img, (1, 2, 0))
            img_hwc = (img_hwc * 255).astype(np.uint8)
            
            # Random augmentation
            aug_choice = np.random.randint(0, 5)
            
            if aug_choice == 0:
                # Horizontal flip
                img_hwc = cv2.flip(img_hwc, 1)
            elif aug_choice == 1:
                # Brightness adjustment
                factor = np.random.uniform(0.7, 1.3)
                img_hwc = np.clip(img_hwc * factor, 0, 255).astype(np.uint8)
            elif aug_choice == 2:
                # Slight rotation
                angle = np.random.uniform(-15, 15)
                h, w = img_hwc.shape[:2]
                M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
                img_hwc = cv2.warpAffine(img_hwc, M, (w, h))
            elif aug_choice == 3:
                # Add noise
                noise = np.random.normal(0, 5, img_hwc.shape).astype(np.int16)
                img_hwc = np.clip(img_hwc.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            else:
                # Contrast adjustment
                factor = np.random.uniform(0.8, 1.2)
                mean = img_hwc.mean()
                img_hwc = np.clip((img_hwc - mean) * factor + mean, 0, 255).astype(np.uint8)
            
            # Convert back to CHW and normalize
            img_hwc = img_hwc.astype(np.float32) / 255.0
            img_chw = np.transpose(img_hwc, (2, 0, 1))
            X_augmented.append(img_chw)
        
        X_aug.append(np.array(X_augmented, dtype=np.float32))
        y_aug.append(y)
    
    X_final = np.concatenate(X_aug, axis=0)
    y_final = np.concatenate(y_aug, axis=0)
    
    # Shuffle
    indices = np.random.permutation(len(X_final))
    X_final = X_final[indices]
    y_final = y_final[indices]
    
    print(f"Augmentation complete: {len(X)} -> {len(X_final)} samples")
    
    return X_final, y_final


def create_data_splits(X, y, train_ratio=0.8):
    """
    Split data into train and validation sets.
    
    Args:
        X: Image data (N, 3, H, W)
        y: Labels (N,)
        train_ratio: Ratio of training data
        
    Returns:
        X_train, y_train, X_val, y_val
    """
    n_train = int(len(X) * train_ratio)
    
    X_train = X[:n_train]
    y_train = y[:n_train]
    X_val = X[n_train:]
    y_val = y[n_train:]
    
    print(f"\nData split:")
    print(f"  Training: {len(X_train)} samples")
    print(f"  Validation: {len(X_val)} samples")
    
    return X_train, y_train, X_val, y_val


def save_dataset_statistics(X, y, output_file='dataset_stats.txt'):
    """
    Save dataset statistics to a file.
    
    Args:
        X: Image data (N, 3, H, W)
        y: Labels (N,)
        output_file: Output file path
    """
    with open(output_file, 'w') as f:
        f.write("Dataset Statistics\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total samples: {len(X)}\n")
        f.write(f"Positive samples (faces): {(y == 1).sum()}\n")
        f.write(f"Negative samples (non-faces): {(y == 0).sum()}\n")
        f.write(f"Shape: {X.shape}\n")
        f.write(f"Data type: {X.dtype}\n")
        f.write(f"Min value: {X.min():.4f}\n")
        f.write(f"Max value: {X.max():.4f}\n")
        f.write(f"Mean value: {X.mean():.4f}\n")
        f.write(f"Std value: {X.std():.4f}\n")
    
    print(f"Statistics saved to {output_file}")
