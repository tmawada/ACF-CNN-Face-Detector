"""
Train ACF + CNN Face Detector with Preprocessed Data

This script trains the hybrid ACF + CNN model using preprocessed face crops.
ACF features are extracted first, then passed to CNN for classification.

Usage:
    python train_acf_cnn.py --train_dir ./data/processed_train --val_dir ./data/processed_val
"""
import sys
sys.path.append('.')

import argparse
from pathlib import Path

from models.acf_detector import ACF_FaceDetector
from utils.preprocessed_loader import (
    load_preprocessed_dataset,
    augment_data,
    save_dataset_statistics
)


def main():
    parser = argparse.ArgumentParser(description='Train ACF + CNN with Preprocessed Data')
    
    # Data parameters
    parser.add_argument('--train_dir', type=str, default='./data/processed_train',
                       help='Path to preprocessed training data directory')
    parser.add_argument('--val_dir', type=str, default=None,
                       help='Path to preprocessed validation data directory (optional)')
    parser.add_argument('--max_train_positives', type=int, default=None,
                       help='Maximum training positive samples (None = all)')
    parser.add_argument('--max_train_negatives', type=int, default=None,
                       help='Maximum training negative samples (None = all)')
    parser.add_argument('--max_val_positives', type=int, default=None,
                       help='Maximum validation positive samples (None = all)')
    parser.add_argument('--max_val_negatives', type=int, default=None,
                       help='Maximum validation negative samples (None = all)')
    parser.add_argument('--balance_classes', action='store_true',
                       help='Balance positive and negative samples')
    parser.add_argument('--augment', action='store_true',
                       help='Apply data augmentation')
    parser.add_argument('--augmentation_factor', type=int, default=2,
                       help='Data augmentation factor (default: 2)')
    parser.add_argument('--train_val_split', type=float, default=0.9,
                       help='Train/val split ratio if no separate val set (default: 0.9)')
    
    # Model parameters
    parser.add_argument('--window_size', type=int, default=64,
                       help='Detection window size (default: 64)')
    parser.add_argument('--output', type=str, default='acf_cnn_detector',
                       help='Output model path (without extension)')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size (default: 64)')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of epochs (default: 20)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--weight_decay', type=float, default=0.0001,
                       help='Weight decay (default: 0.0001)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("ACF + CNN Face Detector Training (Preprocessed Data)")
    print("="*80)
    print("\nConfiguration:")
    print(f"  Training data: {args.train_dir}")
    print(f"  Validation data: {args.val_dir if args.val_dir else 'Split from training'}")
    print(f"  Window size: {args.window_size}x{args.window_size}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Balance classes: {args.balance_classes}")
    print(f"  Data augmentation: {args.augment}")
    if args.augment:
        print(f"  Augmentation factor: {args.augmentation_factor}")
    print(f"\n⚠️  Note: ACF feature extraction will be slower than pure CNN")
    print()
    
    # Load training data
    print("="*80)
    print("Loading Training Data")
    print("="*80)
    train_positive_dir = Path(args.train_dir) / 'positive'
    train_negative_dir = Path(args.train_dir) / 'negative'
    
    X_train, y_train = load_preprocessed_dataset(
        positive_dir=train_positive_dir,
        negative_dir=train_negative_dir,
        max_positives=args.max_train_positives,
        max_negatives=args.max_train_negatives,
        balance_classes=args.balance_classes,
        shuffle=True
    )
    
    # Apply data augmentation
    if args.augment:
        X_train, y_train = augment_data(X_train, y_train, args.augmentation_factor)
    
    # Load or split validation data
    if args.val_dir:
        print("\n" + "="*80)
        print("Loading Validation Data")
        print("="*80)
        val_positive_dir = Path(args.val_dir) / 'positive'
        val_negative_dir = Path(args.val_dir) / 'negative'
        
        X_val, y_val = load_preprocessed_dataset(
            positive_dir=val_positive_dir,
            negative_dir=val_negative_dir,
            max_positives=args.max_val_positives,
            max_negatives=args.max_val_negatives,
            balance_classes=args.balance_classes,
            shuffle=True
        )
    else:
        # Split training data
        print(f"\nSplitting data (train: {args.train_val_split:.1%}, val: {1-args.train_val_split:.1%})")
        n_train = int(len(X_train) * args.train_val_split)
        X_val = X_train[n_train:]
        y_val = y_train[n_train:]
        X_train = X_train[:n_train]
        y_train = y_train[:n_train]
        
        print(f"  Training: {len(X_train)} samples")
        print(f"  Validation: {len(X_val)} samples")
    
    # Save dataset statistics
    save_dataset_statistics(X_train, y_train, f'{args.output}_train_stats.txt')
    save_dataset_statistics(X_val, y_val, f'{args.output}_val_stats.txt')
    
    # Initialize detector
    print("\n" + "="*80)
    print("Initializing ACF + CNN Model")
    print("="*80)
    detector = ACF_FaceDetector(window_size=(args.window_size, args.window_size))
    print("Model uses:")
    print("  - 10-channel ACF features (L, U, V, magnitude, 6 orientations)")
    print("  - 3-layer CNN for classification")
    print("  - Combines handcrafted + learned features")
    
    # Train model
    print("\n" + "="*80)
    print("Training Model")
    print("="*80)
    print("⚠️  ACF extraction will take additional time...")
    detector.train(
        X_train, y_train,
        X_val, y_val,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Save model
    output_path = f"{args.output}.pth"
    print(f"\nSaving model to {output_path}...")
    detector.save(output_path)
    
    print("\n" + "="*80)
    print("Training Complete!")
    print("="*80)
    print(f"\nModel saved to: {output_path}")
    print(f"Training stats: {args.output}_train_stats.txt")
    print(f"Validation stats: {args.output}_val_stats.txt")
    print(f"\nTo use this model:")
    print(f"  python detect_acf.py --model {output_path} --image <image> --output result.jpg")


if __name__ == '__main__':
    main()
