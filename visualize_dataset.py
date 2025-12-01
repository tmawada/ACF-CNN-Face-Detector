"""
Visualize Preprocessed Dataset

This script helps you inspect the quality of preprocessed face crops
to ensure they look correct before training.
"""
import argparse
import cv2
import numpy as np
from pathlib import Path
import random


def visualize_samples(positive_dir, negative_dir, num_samples=20, save_path='dataset_preview.jpg'):
    """
    Create a visual grid of positive and negative samples.
    
    Args:
        positive_dir: Directory with positive samples
        negative_dir: Directory with negative samples
        num_samples: Number of samples to show from each class
        save_path: Path to save visualization
    """
    print("="*80)
    print("Dataset Visualization")
    print("="*80)
    
    # Load samples
    print(f"\nLoading samples from:")
    print(f"  Positive: {positive_dir}")
    print(f"  Negative: {negative_dir}")
    
    pos_files = list(Path(positive_dir).glob('**/*.jpg'))
    neg_files = list(Path(negative_dir).glob('**/*.jpg'))
    
    print(f"\nFound:")
    print(f"  {len(pos_files)} positive samples")
    print(f"  {len(neg_files)} negative samples")
    
    # Random sample
    num_samples = min(num_samples, len(pos_files), len(neg_files))
    pos_samples = random.sample(pos_files, num_samples)
    neg_samples = random.sample(neg_files, num_samples)
    
    # Load images
    pos_images = []
    for path in pos_samples:
        img = cv2.imread(str(path))
        if img is not None:
            pos_images.append(img)
    
    neg_images = []
    for path in neg_samples:
        img = cv2.imread(str(path))
        if img is not None:
            neg_images.append(img)
    
    if len(pos_images) == 0 or len(neg_images) == 0:
        print("Error: Could not load images")
        return
    
    # Get size
    h, w = pos_images[0].shape[:2]
    
    # Create grid
    print(f"\nCreating visualization grid...")
    grid_rows = 4
    grid_cols = num_samples // 2
    
    # Create positive grid
    pos_rows = []
    for i in range(grid_rows // 2):
        row_images = pos_images[i*grid_cols:(i+1)*grid_cols]
        if len(row_images) < grid_cols:
            # Pad with black
            row_images += [np.zeros((h, w, 3), dtype=np.uint8)] * (grid_cols - len(row_images))
        row = np.hstack(row_images)
        pos_rows.append(row)
    
    pos_grid = np.vstack(pos_rows)
    
    # Create negative grid
    neg_rows = []
    for i in range(grid_rows // 2):
        row_images = neg_images[i*grid_cols:(i+1)*grid_cols]
        if len(row_images) < grid_cols:
            # Pad with black
            row_images += [np.zeros((h, w, 3), dtype=np.uint8)] * (grid_cols - len(row_images))
        row = np.hstack(row_images)
        neg_rows.append(row)
    
    neg_grid = np.vstack(neg_rows)
    
    # Add labels
    label_h = 40
    pos_label = np.zeros((label_h, pos_grid.shape[1], 3), dtype=np.uint8)
    pos_label[:] = (0, 255, 0)  # Green
    cv2.putText(pos_label, 'POSITIVE SAMPLES (FACES)', (20, 28),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    neg_label = np.zeros((label_h, neg_grid.shape[1], 3), dtype=np.uint8)
    neg_label[:] = (0, 0, 255)  # Red
    cv2.putText(neg_label, 'NEGATIVE SAMPLES (NON-FACES)', (20, 28),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Combine
    visualization = np.vstack([
        pos_label,
        pos_grid,
        np.zeros((20, pos_grid.shape[1], 3), dtype=np.uint8),  # Spacer
        neg_label,
        neg_grid
    ])
    
    # Save
    cv2.imwrite(save_path, visualization)
    print(f"\nVisualization saved to: {save_path}")
    print(f"Grid size: {grid_rows}x{grid_cols} = {num_samples} samples per class")
    
    # Display statistics
    print("\n" + "="*80)
    print("Dataset Statistics")
    print("="*80)
    print(f"Total positive samples: {len(pos_files)}")
    print(f"Total negative samples: {len(neg_files)}")
    print(f"Ratio (neg:pos): {len(neg_files)/len(pos_files):.2f}:1")
    print(f"Sample size: {w}x{h}")


def analyze_dataset(positive_dir, negative_dir):
    """
    Analyze dataset composition and provide statistics.
    
    Args:
        positive_dir: Directory with positive samples
        negative_dir: Directory with negative samples
    """
    print("="*80)
    print("Dataset Analysis")
    print("="*80)
    
    pos_files = list(Path(positive_dir).glob('**/*.jpg'))
    neg_files = list(Path(negative_dir).glob('**/*.jpg'))
    
    print(f"\n📊 Sample Counts:")
    print(f"  Positive (faces):     {len(pos_files):,}")
    print(f"  Negative (non-faces): {len(neg_files):,}")
    print(f"  Total:                {len(pos_files) + len(neg_files):,}")
    print(f"  Ratio (neg:pos):      {len(neg_files)/len(pos_files) if len(pos_files) > 0 else 0:.2f}:1")
    
    # Analyze by category
    print(f"\n📁 Category Breakdown:")
    
    # Positive categories
    pos_categories = {}
    for f in pos_files:
        category = f.parent.name
        pos_categories[category] = pos_categories.get(category, 0) + 1
    
    print(f"\n  Positive samples by category (top 10):")
    for cat, count in sorted(pos_categories.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"    {cat}: {count}")
    
    # Negative categories
    neg_categories = {}
    for f in neg_files:
        category = f.parent.name
        neg_categories[category] = neg_categories.get(category, 0) + 1
    
    print(f"\n  Negative samples by category (top 10):")
    for cat, count in sorted(neg_categories.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"    {cat}: {count}")
    
    # Check image sizes
    print(f"\n🔍 Checking sample images...")
    sample_files = random.sample(pos_files + neg_files, min(50, len(pos_files) + len(neg_files)))
    
    sizes = []
    for f in sample_files:
        img = cv2.imread(str(f))
        if img is not None:
            sizes.append(img.shape[:2])
    
    if sizes:
        sizes = np.array(sizes)
        print(f"  Image dimensions (H x W):")
        print(f"    Most common: {sizes[0][0]}x{sizes[0][1]}")
        unique_sizes = np.unique(sizes, axis=0)
        if len(unique_sizes) > 1:
            print(f"    ⚠️  Warning: Found {len(unique_sizes)} different sizes!")
            for size in unique_sizes[:5]:
                count = np.sum((sizes == size).all(axis=1))
                print(f"      {size[0]}x{size[1]}: {count} images")
    
    # Recommendations
    print(f"\n💡 Recommendations:")
    ratio = len(neg_files) / len(pos_files) if len(pos_files) > 0 else 0
    
    if ratio < 1:
        print(f"  ⚠️  Low negative-to-positive ratio ({ratio:.2f}:1)")
        print(f"      Consider extracting more negative samples")
        print(f"      Recommended ratio: 2:1 to 5:1")
    elif ratio > 10:
        print(f"  ⚠️  High negative-to-positive ratio ({ratio:.2f}:1)")
        print(f"      Consider using --balance_classes during training")
    else:
        print(f"  ✓ Good negative-to-positive ratio ({ratio:.2f}:1)")
    
    total_samples = len(pos_files) + len(neg_files)
    if total_samples < 1000:
        print(f"  ⚠️  Small dataset ({total_samples:,} samples)")
        print(f"      Consider using data augmentation (--augment)")
    elif total_samples < 10000:
        print(f"  ✓ Moderate dataset size ({total_samples:,} samples)")
        print(f"      Data augmentation recommended")
    else:
        print(f"  ✓ Large dataset ({total_samples:,} samples)")
    
    if len(unique_sizes) > 1:
        print(f"  ⚠️  Inconsistent image sizes detected")
        print(f"      This should not happen if preprocessing was correct")
        print(f"      Check preprocessing parameters")


def main():
    parser = argparse.ArgumentParser(description='Visualize Preprocessed Dataset')
    
    parser.add_argument('--data_dir', type=str, default='./data/processed_train',
                       help='Base directory with processed data')
    parser.add_argument('--positive_dir', type=str, default=None,
                       help='Directory with positive samples (overrides data_dir)')
    parser.add_argument('--negative_dir', type=str, default=None,
                       help='Directory with negative samples (overrides data_dir)')
    parser.add_argument('--num_samples', type=int, default=20,
                       help='Number of samples to visualize from each class')
    parser.add_argument('--output', type=str, default='dataset_preview.jpg',
                       help='Output visualization path')
    parser.add_argument('--analyze_only', action='store_true',
                       help='Only analyze dataset without creating visualization')
    
    args = parser.parse_args()
    
    # Determine directories
    if args.positive_dir and args.negative_dir:
        positive_dir = args.positive_dir
        negative_dir = args.negative_dir
    else:
        positive_dir = str(Path(args.data_dir) / 'positive')
        negative_dir = str(Path(args.data_dir) / 'negative')
    
    # Check if directories exist
    if not Path(positive_dir).exists():
        print(f"Error: Positive directory not found: {positive_dir}")
        print("\nMake sure to run preprocessing first:")
        print("  python preprocess_dataset.py --split train")
        return
    
    if not Path(negative_dir).exists():
        print(f"Error: Negative directory not found: {negative_dir}")
        print("\nMake sure to run preprocessing first:")
        print("  python preprocess_dataset.py --split train")
        return
    
    # Analyze dataset
    analyze_dataset(positive_dir, negative_dir)
    
    # Visualize samples
    if not args.analyze_only:
        print("\n")
        visualize_samples(positive_dir, negative_dir, args.num_samples, args.output)
        print(f"\n✓ Open {args.output} to inspect sample quality")


if __name__ == '__main__':
    main()
