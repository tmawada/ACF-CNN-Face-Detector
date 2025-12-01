"""
Train SmallCNN Face Detector

Simple training script for CNN-based face detection.
"""
import sys
sys.path.append('.')

import argparse
from pathlib import Path

from models.detector import FaceDetector
from utils.data_utils import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description='Train SmallCNN Face Detector')
    
    # Data parameters
    parser.add_argument('--train_annotation', type=str, required=True,
                       help='Path to training annotation file')
    parser.add_argument('--train_images', type=str, required=True,
                       help='Path to training images directory')
    parser.add_argument('--val_annotation', type=str, default=None,
                       help='Path to validation annotation file')
    parser.add_argument('--val_images', type=str, default=None,
                       help='Path to validation images directory')
    parser.add_argument('--max_train_images', type=int, default=None,
                       help='Maximum training images (None = all)')
    parser.add_argument('--max_val_images', type=int, default=None,
                       help='Maximum validation images (None = all)')
    
    # Model parameters
    parser.add_argument('--window_size', type=int, default=64,
                       help='Detection window size (default: 64)')
    parser.add_argument('--output', type=str, default='trained_detector',
                       help='Output model path (without extension)')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--epochs', type=int, default=15,
                       help='Number of epochs (default: 15)')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                       help='Learning rate (default: 0.0001)')
    parser.add_argument('--weight_decay', type=float, default=0.00001,
                       help='Weight decay (default: 0.00001)')
    
    # Data extraction parameters
    parser.add_argument('--filter_clean_only', action='store_true',
                       help='Only use clean faces (no blur/occlusion)')
    parser.add_argument('--num_neg_per_pos', type=int, default=3,
                       help='Number of negatives per positive (default: 3)')
    parser.add_argument('--min_face_size', type=int, default=20,
                       help='Minimum face size in pixels (default: 20)')
    parser.add_argument('--neg_iou_thresh', type=float, default=0.15,
                       help='Max IoU for negatives (default: 0.15)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("SmallCNN Face Detector Training")
    print("="*80)
    print("\nConfiguration:")
    print(f"  Window size: {args.window_size}x{args.window_size}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Num negatives per positive: {args.num_neg_per_pos}")
    print(f"  Filter clean only: {args.filter_clean_only}")
    print(f"  Min face size: {args.min_face_size}px")
    print(f"  Negative IoU threshold: {args.neg_iou_thresh}")
    print()
    
    # Prepare training data
    print("="*80)
    print("Preparing Training Data")
    print("="*80)
    X_train, y_train = prepare_dataset(
        annotation_file=args.train_annotation,
        image_base_dir=args.train_images,
        max_images=args.max_train_images,
        window_size=(args.window_size, args.window_size),
        filter_clean_only=args.filter_clean_only,
        num_neg_per_pos=args.num_neg_per_pos,
        min_face_size=args.min_face_size,
        neg_iou_thresh=args.neg_iou_thresh
    )
    
    # Prepare validation data
    X_val, y_val = None, None
    if args.val_annotation and args.val_images:
        print("\n" + "="*80)
        print("Preparing Validation Data")
        print("="*80)
        X_val, y_val = prepare_dataset(
            annotation_file=args.val_annotation,
            image_base_dir=args.val_images,
            max_images=args.max_val_images,
            window_size=(args.window_size, args.window_size),
            filter_clean_only=args.filter_clean_only,
            num_neg_per_pos=args.num_neg_per_pos,
            min_face_size=args.min_face_size,
            neg_iou_thresh=args.neg_iou_thresh
        )
    
    # Create detector
    detector = FaceDetector(window_size=(args.window_size, args.window_size))
    
    # Train
    history = detector.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Save model
    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    detector.save(args.output)
    
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"Model saved to: {args.output}.pth and {args.output}.pkl")
    print("\nNext steps:")
    print(f"  1. Test: python detect.py --model {args.output} --image <image_path>")
    print(f"  2. Evaluate: python evaluate.py --model {args.output} --annotation <ann_file> --images <img_dir>")


if __name__ == '__main__':
    main()
