"""
Test preprocessing on a small subset of data.

This script tests the preprocessing pipeline on a small number of images
to verify everything works correctly before processing the full dataset.
"""
import sys
sys.path.append('.')

import cv2
import numpy as np
from pathlib import Path
from preprocess_dataset import (
    parse_wider_annotation,
    extract_face_crops,
    extract_negative_samples
)


def visualize_crops(positive_dir, negative_dir, num_samples=10):
    """
    Visualize some preprocessed face crops to verify quality.
    
    Args:
        positive_dir: Directory with positive samples
        negative_dir: Directory with negative samples
        num_samples: Number of samples to display from each class
    """
    import matplotlib.pyplot as plt
    
    # Get sample files
    pos_files = list(Path(positive_dir).glob('**/*.jpg'))[:num_samples]
    neg_files = list(Path(negative_dir).glob('**/*.jpg'))[:num_samples]
    
    # Create figure
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 4))
    fig.suptitle('Preprocessed Face Crops (Top: Faces, Bottom: Non-faces)')
    
    # Display positive samples
    for i, img_path in enumerate(pos_files):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(img)
        axes[0, i].axis('off')
        axes[0, i].set_title(f'Face {i+1}', fontsize=8)
    
    # Display negative samples
    for i, img_path in enumerate(neg_files):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[1, i].imshow(img)
        axes[1, i].axis('off')
        axes[1, i].set_title(f'Non-face {i+1}', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('preprocessing_samples.png', dpi=150, bbox_inches='tight')
    print("Visualization saved to preprocessing_samples.png")
    plt.show()


def test_preprocessing():
    """Test preprocessing on a small subset."""
    print("="*80)
    print("Testing Preprocessing Pipeline")
    print("="*80)
    
    # Test with a few images from training set
    annotation_file = './data/wider_face_split/wider_face_train_bbx_gt.txt'
    image_base_dir = './data/WIDER_train/images'
    output_dir = './data/test_preprocessing'
    
    # Parse annotations
    print("\nParsing annotations...")
    annotations = parse_wider_annotation(annotation_file, filter_clean_only=True, min_size=20)
    
    # Get first 5 images
    image_paths = list(annotations.keys())[:5]
    print(f"Testing with {len(image_paths)} images")
    
    # Create output directories
    output_positive_dir = Path(output_dir) / 'positive'
    output_negative_dir = Path(output_dir) / 'negative'
    output_positive_dir.mkdir(parents=True, exist_ok=True)
    output_negative_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each image
    total_faces = 0
    total_negatives = 0
    
    print("\nProcessing images...")
    for img_path in image_paths:
        print(f"  Processing: {img_path}")
        
        # Extract faces
        num_faces = extract_face_crops(
            img_path, annotations[img_path], output_positive_dir,
            image_base_dir, target_size=(64, 64), add_context=0.1
        )
        total_faces += num_faces
        print(f"    Extracted {num_faces} faces")
        
        # Extract negatives
        num_negatives = extract_negative_samples(
            img_path, annotations[img_path], output_negative_dir,
            image_base_dir, target_size=(64, 64), num_negatives=3
        )
        total_negatives += num_negatives
        print(f"    Extracted {num_negatives} negatives")
    
    print("\n" + "="*80)
    print("Test Complete!")
    print("="*80)
    print(f"Total face crops: {total_faces}")
    print(f"Total negative samples: {total_negatives}")
    print(f"Output directory: {output_dir}")
    
    # Visualize results
    print("\nGenerating visualization...")
    try:
        visualize_crops(output_positive_dir, output_negative_dir, num_samples=min(10, total_faces))
    except ImportError:
        print("Matplotlib not available. Skipping visualization.")
        print("You can manually inspect the images in:")
        print(f"  Faces: {output_positive_dir}")
        print(f"  Non-faces: {output_negative_dir}")
    except Exception as e:
        print(f"Visualization failed: {e}")
        print("You can manually inspect the images in:")
        print(f"  Faces: {output_positive_dir}")
        print(f"  Non-faces: {output_negative_dir}")


if __name__ == '__main__':
    test_preprocessing()
