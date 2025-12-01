"""
Preprocess WIDER FACE Dataset

This script crops individual faces from the WIDER FACE dataset based on annotations
and saves them as separate image files. This helps the model focus on face regions
rather than learning from background objects.

Usage:
    python preprocess_dataset.py --split train
    python preprocess_dataset.py --split val
"""
import argparse
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random


def parse_wider_annotation(annotation_file, filter_clean_only=True, min_size=20):
    """
    Parse WIDER Face annotation file.
    
    Args:
        annotation_file: Path to WIDER Face annotation txt file
        filter_clean_only: If True, only keep clean faces (no blur, occlusion, etc.)
        min_size: Minimum face width/height in pixels
        
    Returns:
        Dictionary: {image_path: annotations_array}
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
                    
                    # Filter based on quality and size
                    is_valid = (w >= min_size and h >= min_size and invalid == 0)
                    
                    if filter_clean_only:
                        is_valid = is_valid and (blur == 0 and occlusion == 0 and pose == 0)
                    
                    if is_valid:
                        face_boxes.append([x, y, w, h, blur, expression, illumination, 
                                         invalid, occlusion, pose])
            
            if len(face_boxes) > 0:
                annotations[img_path] = np.array(face_boxes)
        else:
            i += 1
    
    return annotations


def extract_face_crops(image_path, annotations, output_dir, image_base_dir, 
                       target_size=(64, 64), add_context=0.1):
    """
    Extract face crops from an image and save them.
    
    Args:
        image_path: Relative path to image
        annotations: Face annotations for this image
        output_dir: Directory to save crops
        image_base_dir: Base directory for input images
        target_size: Target size for face crops (width, height)
        add_context: Additional context around face (as fraction of size)
        
    Returns:
        Number of faces extracted
    """
    # Load image
    full_path = Path(image_base_dir) / image_path
    image = cv2.imread(str(full_path))
    
    if image is None:
        return 0
    
    height, width = image.shape[:2]
    num_extracted = 0
    
    # Create output subdirectory based on image path
    img_name = Path(image_path).stem
    img_dir = Path(image_path).parent
    
    # Extract each face
    for idx, ann in enumerate(annotations):
        x, y, w, h = map(int, ann[:4])
        
        # Add context around the face
        ctx_w = int(w * add_context)
        ctx_h = int(h * add_context)
        
        x1 = max(0, x - ctx_w)
        y1 = max(0, y - ctx_h)
        x2 = min(width, x + w + ctx_w)
        y2 = min(height, y + h + ctx_h)
        
        # Extract crop
        crop = image[y1:y2, x1:x2]
        
        if crop.size == 0:
            continue
        
        # Resize to target size
        crop_resized = cv2.resize(crop, target_size)
        
        # Create output path
        output_subdir = output_dir / img_dir
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_subdir / f"{img_name}_face_{idx}.jpg"
        cv2.imwrite(str(output_path), crop_resized)
        
        num_extracted += 1
    
    return num_extracted


def extract_negative_samples(image_path, annotations, output_dir, image_base_dir,
                            target_size=(64, 64), num_negatives=5, iou_thresh=0.15):
    """
    Extract negative (non-face) samples from an image.
    
    Args:
        image_path: Relative path to image
        annotations: Face annotations for this image
        output_dir: Directory to save crops
        image_base_dir: Base directory for input images
        target_size: Target size for crops
        num_negatives: Number of negative samples to extract per image
        iou_thresh: Maximum IoU with faces for negative samples
        
    Returns:
        Number of negatives extracted
    """
    # Load image
    full_path = Path(image_base_dir) / image_path
    image = cv2.imread(str(full_path))
    
    if image is None:
        return 0
    
    height, width = image.shape[:2]
    gt_boxes = annotations[:, :4]  # x, y, w, h
    
    num_extracted = 0
    max_attempts = num_negatives * 10
    attempts = 0
    
    # Calculate average face size
    avg_w = int(np.mean(gt_boxes[:, 2]))
    avg_h = int(np.mean(gt_boxes[:, 3]))
    
    img_name = Path(image_path).stem
    img_dir = Path(image_path).parent
    
    while num_extracted < num_negatives and attempts < max_attempts:
        attempts += 1
        
        # Sample random window with diverse sizes
        if np.random.rand() < 0.5:
            # Around face sizes (harder negatives)
            w = np.random.randint(int(avg_w * 0.5), int(avg_w * 1.5) + 1)
            h = np.random.randint(int(avg_h * 0.5), int(avg_h * 1.5) + 1)
        else:
            # Different scales
            scale = np.random.choice([0.3, 0.6, 0.8, 1.2, 1.8])
            w = int(avg_w * scale)
            h = int(avg_h * scale)
        
        w = max(20, min(w, width - 1))
        h = max(20, min(h, height - 1))
        
        if w >= width or h >= height:
            continue
        
        x = np.random.randint(0, width - w)
        y = np.random.randint(0, height - h)
        
        # Check IoU with all ground truth boxes
        candidate = np.array([[x, y, w, h]])
        ious = compute_iou_batch(candidate, gt_boxes)
        max_iou = np.max(ious)
        
        # Accept if IoU is low (background)
        if max_iou < iou_thresh:
            crop = image[y:y+h, x:x+w]
            
            if crop.size == 0:
                continue
            
            # Resize to target size
            crop_resized = cv2.resize(crop, target_size)
            
            # Create output path
            output_subdir = output_dir / img_dir
            output_subdir.mkdir(parents=True, exist_ok=True)
            
            output_path = output_subdir / f"{img_name}_neg_{num_extracted}.jpg"
            cv2.imwrite(str(output_path), crop_resized)
            
            num_extracted += 1
    
    return num_extracted


def compute_iou_batch(boxes1, boxes2):
    """Compute IoU between two sets of boxes."""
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


def preprocess_wider_face(split='train', filter_clean_only=True, min_face_size=20,
                          target_size=(64, 64), add_context=0.1, 
                          extract_negatives=True, num_negatives=3, max_images=None):
    """
    Preprocess WIDER FACE dataset by extracting face crops.
    
    Args:
        split: 'train', 'val', or 'test'
        filter_clean_only: Only use clean faces
        min_face_size: Minimum face size in pixels
        target_size: Target size for crops (width, height)
        add_context: Additional context around face (as fraction)
        extract_negatives: Whether to extract negative samples
        num_negatives: Number of negatives per image
        max_images: Maximum images to process (None for all)
    """
    print("="*80)
    print(f"Preprocessing WIDER FACE Dataset - {split.upper()} Split")
    print("="*80)
    
    # Set paths
    if split == 'train':
        annotation_file = './data/wider_face_split/wider_face_train_bbx_gt.txt'
        image_base_dir = './data/WIDER_train/images'
        output_base_dir = './data/processed_train'
    elif split == 'val':
        annotation_file = './data/wider_face_split/wider_face_val_bbx_gt.txt'
        image_base_dir = './data/WIDER_val/images'
        output_base_dir = './data/processed_val'
    else:
        raise ValueError(f"Invalid split: {split}")
    
    # Create output directories
    output_positive_dir = Path(output_base_dir) / 'positive'
    output_negative_dir = Path(output_base_dir) / 'negative'
    output_positive_dir.mkdir(parents=True, exist_ok=True)
    output_negative_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nConfiguration:")
    print(f"  Annotation file: {annotation_file}")
    print(f"  Image directory: {image_base_dir}")
    print(f"  Output directory: {output_base_dir}")
    print(f"  Filter clean only: {filter_clean_only}")
    print(f"  Min face size: {min_face_size}px")
    print(f"  Target size: {target_size[0]}x{target_size[1]}")
    print(f"  Context padding: {add_context * 100}%")
    print(f"  Extract negatives: {extract_negatives}")
    if extract_negatives:
        print(f"  Negatives per image: {num_negatives}")
    
    # Parse annotations
    print("\nParsing annotations...")
    annotations = parse_wider_annotation(annotation_file, filter_clean_only, min_face_size)
    
    image_paths = list(annotations.keys())
    if max_images:
        image_paths = image_paths[:max_images]
    
    print(f"Found {len(image_paths)} images with valid faces")
    
    # Process images
    total_faces = 0
    total_negatives = 0
    failed_images = 0
    
    print("\nExtracting face crops...")
    for img_path in tqdm(image_paths, desc="Processing images"):
        try:
            # Extract positive samples (faces)
            num_faces = extract_face_crops(
                img_path, annotations[img_path], output_positive_dir,
                image_base_dir, target_size, add_context
            )
            total_faces += num_faces
            
            # Extract negative samples
            if extract_negatives:
                num_negs = extract_negative_samples(
                    img_path, annotations[img_path], output_negative_dir,
                    image_base_dir, target_size, num_negatives
                )
                total_negatives += num_negs
                
        except Exception as e:
            failed_images += 1
            if failed_images <= 5:  # Print first few errors
                print(f"\nError processing {img_path}: {e}")
    
    print("\n" + "="*80)
    print("Preprocessing Complete!")
    print("="*80)
    print(f"\nStatistics:")
    print(f"  Images processed: {len(image_paths) - failed_images}/{len(image_paths)}")
    print(f"  Face crops extracted: {total_faces}")
    if extract_negatives:
        print(f"  Negative samples extracted: {total_negatives}")
    print(f"  Failed images: {failed_images}")
    print(f"\nOutput directories:")
    print(f"  Faces: {output_positive_dir}")
    if extract_negatives:
        print(f"  Negatives: {output_negative_dir}")


def main():
    parser = argparse.ArgumentParser(description='Preprocess WIDER FACE Dataset')
    
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val'],
                       help='Dataset split to process')
    parser.add_argument('--filter_clean_only', action='store_true',
                       help='Only use clean faces (no blur/occlusion)')
    parser.add_argument('--min_face_size', type=int, default=20,
                       help='Minimum face size in pixels')
    parser.add_argument('--target_size', type=int, default=64,
                       help='Target size for face crops (both width and height)')
    parser.add_argument('--add_context', type=float, default=0.1,
                       help='Additional context around face (as fraction)')
    parser.add_argument('--no_negatives', action='store_true',
                       help='Do not extract negative samples')
    parser.add_argument('--num_negatives', type=int, default=3,
                       help='Number of negative samples per image')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum images to process (for testing)')
    
    args = parser.parse_args()
    
    preprocess_wider_face(
        split=args.split,
        filter_clean_only=args.filter_clean_only,
        min_face_size=args.min_face_size,
        target_size=(args.target_size, args.target_size),
        add_context=args.add_context,
        extract_negatives=not args.no_negatives,
        num_negatives=args.num_negatives,
        max_images=args.max_images
    )


if __name__ == '__main__':
    main()
