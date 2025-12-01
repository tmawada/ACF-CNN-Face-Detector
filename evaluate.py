"""
Evaluate Face Detector

Evaluates trained SmallCNN detector on WIDER Face validation set with IoU-based metrics.
"""
import sys
sys.path.append('.')

import argparse
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from models.detector import FaceDetector
from utils.data_utils import parse_wider_annotation, load_image, compute_iou_batch


def compute_metrics(detections, ground_truths, iou_threshold=0.5):
    """
    Compute precision, recall, F1 from detections and ground truths
    
    Args:
        detections: List of detected boxes [(x, y, w, h, score), ...]
        ground_truths: List of ground truth boxes [(x, y, w, h), ...]
        iou_threshold: IoU threshold to consider detection as correct
        
    Returns:
        tp: True positives count
        fp: False positives count
        fn: False negatives count
    """
    if len(detections) == 0 and len(ground_truths) == 0:
        return 0, 0, 0
    
    if len(detections) == 0:
        return 0, 0, len(ground_truths)
    
    if len(ground_truths) == 0:
        return 0, len(detections), 0
    
    # Extract detection boxes (without scores)
    det_boxes = np.array([d[:4] for d in detections])  # (N, 4)
    gt_boxes = np.array(ground_truths)  # (M, 4)
    
    # Compute IoU matrix (N x M)
    ious = compute_iou_batch(det_boxes, gt_boxes)
    
    # Match detections to ground truths
    tp = 0
    matched_gt = set()
    
    # For each detection, find best matching ground truth
    for det_idx in range(len(detections)):
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx in range(len(ground_truths)):
            if gt_idx not in matched_gt and ious[det_idx, gt_idx] > best_iou:
                best_iou = ious[det_idx, gt_idx]
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_idx)
    
    fp = len(detections) - tp
    fn = len(ground_truths) - tp
    
    return tp, fp, fn


def main():
    parser = argparse.ArgumentParser(description='Evaluate face detector')
    
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model (without extension)')
    parser.add_argument('--annotation', type=str, required=True,
                       help='Path to WIDER Face annotation file')
    parser.add_argument('--image_dir', type=str, required=True,
                       help='Directory containing images')
    
    # Detection parameters
    parser.add_argument('--score_threshold', type=float, default=0.5,
                       help='Minimum confidence score (default: 0.5)')
    parser.add_argument('--nms_threshold', type=float, default=0.3,
                       help='NMS IoU threshold (default: 0.3)')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                       help='IoU threshold for matching (default: 0.5)')
    parser.add_argument('--stride', type=int, default=8,
                       help='Sliding window stride (default: 8)')
    parser.add_argument('--scales', type=float, nargs='+',
                       default=[0.5, 0.75, 1.0, 1.25, 1.5],
                       help='Multi-scale pyramid scales')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Inference batch size (default: 64)')
    parser.add_argument('--max_images', type=int, default=None,
                       help='Maximum number of images to evaluate (None = all)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Face Detector Evaluation")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Score threshold: {args.score_threshold}")
    print(f"  NMS threshold: {args.nms_threshold}")
    print(f"  IoU threshold: {args.iou_threshold}")
    print(f"  Stride: {args.stride}")
    print(f"  Scales: {args.scales}")
    print()
    
    # Load detector
    print("Loading model...")
    detector = FaceDetector()
    detector.load(args.model)
    
    # Parse annotations
    print(f"Parsing annotations from: {args.annotation}")
    annotations = parse_wider_annotation(args.annotation)
    
    if args.max_images:
        annotations = dict(list(annotations.items())[:args.max_images])
    
    print(f"Found {len(annotations)} images")
    
    # Evaluate on all images
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    print("\nEvaluating...")
    for img_path, img_data in tqdm(annotations.items(), desc="Processing"):
        # Load image
        try:
            image = load_image(img_path, args.image_dir)
            if image is None:
                continue
        except Exception as e:
            print(f"\nWarning: Could not load {img_path}: {e}")
            continue
        
        # Get ground truth boxes
        ground_truths = []
        for face in img_data['faces']:
            x, y, w, h = face['bbox']
            ground_truths.append([x, y, w, h])
        
        # Detect faces
        try:
            detections = detector.detect_faces(
                image=image,
                scales=args.scales,
                stride=args.stride,
                score_threshold=args.score_threshold,
                nms_threshold=args.nms_threshold,
                batch_size=args.batch_size
            )
        except Exception as e:
            print(f"\nWarning: Detection failed for {img_path}: {e}")
            continue
        
        # Compute metrics
        tp, fp, fn = compute_metrics(detections, ground_truths, args.iou_threshold)
        total_tp += tp
        total_fp += fp
        total_fn += fn
    
    # Compute final metrics
    print("\n" + "="*80)
    print("Results")
    print("="*80)
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nTrue Positives:  {total_tp}")
    print(f"False Positives: {total_fp}")
    print(f"False Negatives: {total_fn}")
    print()
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print()


if __name__ == '__main__':
    main()
