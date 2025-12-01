"""
Data utilities for face detection.
Handles WIDER Face dataset loading and preprocessing.
"""
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm


def parse_wider_annotation(annotation_file, filter_clean_only=True):
    """
    Parse WIDER Face annotation file.
    
    Args:
        annotation_file: Path to WIDER Face annotation txt file
        filter_clean_only: If True, only keep clean faces (no blur, occlusion, etc.)
        
    Returns:
        Dictionary: {image_path: annotations_array}
                   annotations_array shape: (N, 10) with columns:
                   [x, y, w, h, blur, expression, illumination, invalid, occlusion, pose]
    """
    annotations = {}
    
    with open(annotation_file, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        if line.endswith('.jpg'):
            img_path = line
            i += 1
            
            num_faces = int(lines[i].strip())
            i += 1
            
            face_boxes = []
            for _ in range(num_faces):
                parts = lines[i].strip().split()
                i += 1
                
                if len(parts) >= 4:
                    x, y, w, h = map(int, parts[:4])
                    
                    # Parse attributes if available
                    if len(parts) >= 10:
                        blur, expression, illumination, invalid, occlusion, pose = map(int, parts[4:10])
                    else:
                        blur, expression, illumination, invalid, occlusion, pose = 0, 0, 0, 0, 0, 0
                    
                    # Filter clean faces if requested
                    if filter_clean_only:
                        if blur == 0 and occlusion == 0 and pose == 0 and invalid == 0:
                            face_boxes.append([x, y, w, h, blur, expression, illumination, 
                                             invalid, occlusion, pose])
                    else:
                        face_boxes.append([x, y, w, h, blur, expression, illumination, 
                                         invalid, occlusion, pose])
            
            if len(face_boxes) > 0:
                annotations[img_path] = np.array(face_boxes)
        else:
            i += 1
    
    return annotations


def load_image(image_path, image_base_dir="."):
    """
    Load image from file.
    
    Args:
        image_path: Relative path to image
        image_base_dir: Base directory for images
        
    Returns:
        Image in BGR format (OpenCV format)
    """
    full_path = Path(image_base_dir) / image_path
    image = cv2.imread(str(full_path))
    
    if image is None:
        raise ValueError(f"Failed to load image: {full_path}")
    
    return image


def extract_training_samples(image, annotations, num_neg_per_pos=3, 
                             min_face_size=20, neg_iou_thresh=0.15, window_size=(64, 64)):
    """
    Extract positive and negative training samples from an image.
    
    Args:
        image: Input image (BGR)
        annotations: Ground truth boxes (N, 10) with format [x, y, w, h, ...]
        num_neg_per_pos: Number of negative samples per positive sample
        min_face_size: Minimum face size to include
        neg_iou_thresh: Maximum IoU for negative samples
        window_size: Detection window size
        
    Returns:
        X: Image crops (N, 3, H, W)
        y: Labels (N,) - 0 for non-face, 1 for face
    """
    X = []
    y = []
    
    height, width = image.shape[:2]
    gt_boxes = annotations[:, :4]  # x, y, w, h
    
    # Filter small faces
    valid_mask = (gt_boxes[:, 2] >= min_face_size) & (gt_boxes[:, 3] >= min_face_size)
    pos_boxes = gt_boxes[valid_mask]
    
    if len(pos_boxes) == 0:
        return np.array(X), np.array(y)
    
    # Extract positive samples (faces)
    for box in pos_boxes:
        x, y_coord, w, h = map(int, box)
        
        # Ensure crop is within image bounds
        if x < 0 or y_coord < 0 or x + w > width or y_coord + h > height:
            continue
        
        crop = extract_crop(image, x, y_coord, w, h, window_size)
        X.append(crop)
        y.append(1)
    
    # Extract negative samples (non-faces)
    num_neg_needed = len([label for label in y if label == 1]) * num_neg_per_pos
    neg_count = 0
    max_attempts = num_neg_needed * 20
    attempts = 0
    
    # Calculate average face size for better negative sampling
    avg_w = int(np.mean(pos_boxes[:, 2]))
    avg_h = int(np.mean(pos_boxes[:, 3]))
    
    while neg_count < num_neg_needed and attempts < max_attempts:
        attempts += 1
        
        # Sample random window with diverse sizes
        if np.random.rand() < 0.5:
            # Around face sizes (harder negatives)
            w = np.random.randint(int(avg_w * 0.5), int(avg_w * 1.5) + 1)
            h = np.random.randint(int(avg_h * 0.5), int(avg_h * 1.5) + 1)
        else:
            # Different scales (easier negatives)
            scale = np.random.choice([0.3, 0.6, 0.8, 1.2, 1.8, 2.5])
            w = int(avg_w * scale)
            h = int(avg_h * scale)
        
        w = max(min_face_size, min(w, width - 1))
        h = max(min_face_size, min(h, height - 1))
        
        if w >= width or h >= height:
            continue
        
        x = np.random.randint(0, width - w)
        y_coord = np.random.randint(0, height - h)
        
        # Check IoU with all ground truth boxes
        candidate = np.array([[x, y_coord, w, h]])
        ious = compute_iou_batch(candidate, pos_boxes)
        max_iou = np.max(ious)
        
        # Accept if IoU is low (background)
        if max_iou < neg_iou_thresh:
            crop = extract_crop(image, x, y_coord, w, h, window_size)
            X.append(crop)
            y.append(0)
            neg_count += 1
    
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


def extract_crop(image, x, y, w, h, target_size):
    """
    Extract and preprocess image crop.
    
    Args:
        image: Input image (BGR)
        x, y, w, h: Crop coordinates
        target_size: Target size (width, height)
        
    Returns:
        Preprocessed crop (3, H, W) normalized to [0, 1]
    """
    # Extract crop
    crop = image[y:y+h, x:x+w]
    
    # Resize
    crop = cv2.resize(crop, target_size)
    
    # BGR to RGB
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    
    # Normalize
    crop = crop.astype(np.float32) / 255.0
    
    # HWC to CHW
    crop = np.transpose(crop, (2, 0, 1))
    
    return crop


def compute_iou_batch(boxes1, boxes2):
    """
    Compute IoU between two sets of boxes.
    
    Args:
        boxes1: (N, 4) array [x, y, w, h]
        boxes2: (M, 4) array [x, y, w, h]
        
    Returns:
        (N, M) array of IoU values
    """
    x11 = boxes1[:, 0][:, None]
    y11 = boxes1[:, 1][:, None]
    x12 = boxes1[:, 0][:, None] + boxes1[:, 2][:, None]
    y12 = boxes1[:, 1][:, None] + boxes1[:, 3][:, None]
    
    x21 = boxes2[:, 0][None, :]
    y21 = boxes2[:, 1][None, :]
    x22 = boxes2[:, 0][None, :] + boxes2[:, 2][None, :]
    y22 = boxes2[:, 1][None, :] + boxes2[:, 3][None, :]
    
    xi1 = np.maximum(x11, x21)
    yi1 = np.maximum(y11, y21)
    xi2 = np.minimum(x12, x22)
    yi2 = np.minimum(y12, y22)
    
    inter_w = np.maximum(0, xi2 - xi1)
    inter_h = np.maximum(0, yi2 - yi1)
    inter = inter_w * inter_h
    
    area1 = boxes1[:, 2][:, None] * boxes1[:, 3][:, None]
    area2 = boxes2[:, 2][None, :] * boxes2[:, 3][None, :]
    
    union = area1 + area2 - inter
    iou = inter / (union + 1e-6)
    
    return iou


def prepare_dataset(annotation_file, image_base_dir, max_images=None, 
                   window_size=(64, 64), filter_clean_only=True, 
                   num_neg_per_pos=3, min_face_size=20, neg_iou_thresh=0.15):
    """
    Prepare training dataset from WIDER Face annotations.
    
    Args:
        annotation_file: Path to annotation file
        image_base_dir: Base directory for images
        max_images: Maximum number of images to process (None for all)
        window_size: Detection window size
        filter_clean_only: Only use clean faces
        num_neg_per_pos: Number of negatives per positive
        min_face_size: Minimum face size
        neg_iou_thresh: Maximum IoU for negatives
        
    Returns:
        X: Image crops (N, 3, H, W)
        y: Labels (N,)
    """
    print("Parsing annotations...")
    annotations = parse_wider_annotation(annotation_file, filter_clean_only)
    
    image_paths = list(annotations.keys())
    if max_images:
        image_paths = image_paths[:max_images]
    
    print(f"Processing {len(image_paths)} images...")
    
    X_list = []
    y_list = []
    
    for img_path in tqdm(image_paths, desc="Extracting samples"):
        try:
            image = load_image(img_path, image_base_dir)
            gt_boxes = annotations[img_path]
            
            X_img, y_img = extract_training_samples(
                image, gt_boxes, 
                num_neg_per_pos=num_neg_per_pos,
                min_face_size=min_face_size,
                neg_iou_thresh=neg_iou_thresh,
                window_size=window_size
            )
            
            if len(X_img) > 0:
                X_list.append(X_img)
                y_list.append(y_img)
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    if len(X_list) == 0:
        raise ValueError("No samples extracted!")
    
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    
    print(f"\nExtracted {len(X)} samples")
    print(f"  Positive (faces): {(y == 1).sum()}")
    print(f"  Negative (non-faces): {(y == 0).sum()}")
    
    return X, y
