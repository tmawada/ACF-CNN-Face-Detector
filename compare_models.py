"""
Compare Models - Before and After Preprocessing

This script compares detection results between models trained on
full images vs preprocessed face crops.
"""
import sys
sys.path.append('.')

import argparse
import cv2
import numpy as np
from pathlib import Path
from models.detector import FaceDetector


def compare_detections(image_path, model1_path, model2_path, 
                      score_threshold=0.5, nms_threshold=0.3,
                      output_path='comparison.jpg'):
    """
    Compare face detection results from two models side-by-side.
    
    Args:
        image_path: Path to test image
        model1_path: Path to first model (e.g., original)
        model2_path: Path to second model (e.g., preprocessed)
        score_threshold: Detection score threshold
        nms_threshold: NMS threshold
        output_path: Path to save comparison image
    """
    print("="*80)
    print("Model Comparison")
    print("="*80)
    print(f"\nModel 1: {model1_path}")
    print(f"Model 2: {model2_path}")
    print(f"Test Image: {image_path}")
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return
    
    h, w = image.shape[:2]
    print(f"Image size: {w}x{h}")
    
    # Load models
    print("\nLoading Model 1...")
    detector1 = FaceDetector()
    detector1.load(model1_path)
    
    print("Loading Model 2...")
    detector2 = FaceDetector()
    detector2.load(model2_path)
    
    # Detect with Model 1
    print("\nDetecting with Model 1...")
    boxes1, scores1 = detector1.detect_faces(
        image, 
        score_threshold=score_threshold,
        nms_threshold=nms_threshold
    )
    print(f"Model 1 detected {len(boxes1)} faces")
    
    # Detect with Model 2
    print("Detecting with Model 2...")
    boxes2, scores2 = detector2.detect_faces(
        image,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold
    )
    print(f"Model 2 detected {len(boxes2)} faces")
    
    # Draw detections on separate copies
    img1 = image.copy()
    img2 = image.copy()
    
    # Draw Model 1 detections (red)
    for box, score in zip(boxes1, scores1):
        x, y, w, h = map(int, box)
        cv2.rectangle(img1, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(img1, f'{score:.2f}', (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # Draw Model 2 detections (green)
    for box, score in zip(boxes2, scores2):
        x, y, w, h = map(int, box)
        cv2.rectangle(img2, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(img2, f'{score:.2f}', (x, y-5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Add labels
    cv2.putText(img1, f'Model 1: {len(boxes1)} faces', (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(img2, f'Model 2: {len(boxes2)} faces', (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Combine side-by-side
    comparison = np.hstack([img1, img2])
    
    # Save
    cv2.imwrite(output_path, comparison)
    print(f"\nComparison saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"Model 1 (Original):     {len(boxes1)} detections")
    print(f"Model 2 (Preprocessed): {len(boxes2)} detections")
    print(f"Difference: {len(boxes2) - len(boxes1):+d} detections")


def batch_compare(test_images_dir, model1_path, model2_path, num_images=10,
                 score_threshold=0.5, nms_threshold=0.3, output_dir='comparisons'):
    """
    Compare models on multiple test images.
    
    Args:
        test_images_dir: Directory with test images
        model1_path: Path to first model
        model2_path: Path to second model
        num_images: Number of test images to process
        score_threshold: Detection threshold
        nms_threshold: NMS threshold
        output_dir: Directory to save comparisons
    """
    print("="*80)
    print("Batch Model Comparison")
    print("="*80)
    
    # Get test images
    test_dir = Path(test_images_dir)
    image_files = list(test_dir.glob('**/*.jpg'))[:num_images]
    
    if len(image_files) == 0:
        print(f"No images found in {test_images_dir}")
        return
    
    print(f"Processing {len(image_files)} images...")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load models
    print("\nLoading models...")
    detector1 = FaceDetector()
    detector1.load(model1_path)
    detector2 = FaceDetector()
    detector2.load(model2_path)
    
    # Process each image
    results = []
    for i, img_path in enumerate(image_files, 1):
        print(f"\nProcessing {i}/{len(image_files)}: {img_path.name}")
        
        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        # Detect with both models
        boxes1, scores1 = detector1.detect_faces(image, score_threshold, nms_threshold)
        boxes2, scores2 = detector2.detect_faces(image, score_threshold, nms_threshold)
        
        print(f"  Model 1: {len(boxes1)} faces")
        print(f"  Model 2: {len(boxes2)} faces")
        
        # Draw detections
        img1 = image.copy()
        img2 = image.copy()
        
        for box, score in zip(boxes1, scores1):
            x, y, w, h = map(int, box)
            cv2.rectangle(img1, (x, y), (x+w, y+h), (0, 0, 255), 2)
        
        for box, score in zip(boxes2, scores2):
            x, y, w, h = map(int, box)
            cv2.rectangle(img2, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Add labels
        cv2.putText(img1, f'Original: {len(boxes1)}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(img2, f'Preprocessed: {len(boxes2)}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Combine and save
        comparison = np.hstack([img1, img2])
        output_file = output_path / f'comparison_{i:03d}_{img_path.name}'
        cv2.imwrite(str(output_file), comparison)
        
        results.append({
            'image': img_path.name,
            'model1_detections': len(boxes1),
            'model2_detections': len(boxes2),
            'difference': len(boxes2) - len(boxes1)
        })
    
    # Print summary
    print("\n" + "="*80)
    print("Batch Comparison Summary")
    print("="*80)
    print(f"{'Image':<40} {'Model 1':<10} {'Model 2':<10} {'Diff':<10}")
    print("-"*80)
    for r in results:
        print(f"{r['image']:<40} {r['model1_detections']:<10} {r['model2_detections']:<10} {r['difference']:+<10}")
    
    avg_model1 = np.mean([r['model1_detections'] for r in results])
    avg_model2 = np.mean([r['model2_detections'] for r in results])
    
    print("-"*80)
    print(f"{'Average':<40} {avg_model1:<10.1f} {avg_model2:<10.1f} {avg_model2-avg_model1:+<10.1f}")
    print(f"\nComparison images saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Compare Face Detection Models')
    
    parser.add_argument('--model1', type=str, required=True,
                       help='Path to first model (e.g., original)')
    parser.add_argument('--model2', type=str, required=True,
                       help='Path to second model (e.g., preprocessed)')
    parser.add_argument('--image', type=str, default=None,
                       help='Single test image path')
    parser.add_argument('--test_dir', type=str, default=None,
                       help='Directory with test images (for batch mode)')
    parser.add_argument('--num_images', type=int, default=10,
                       help='Number of images to process in batch mode')
    parser.add_argument('--score_threshold', type=float, default=0.5,
                       help='Detection score threshold')
    parser.add_argument('--nms_threshold', type=float, default=0.3,
                       help='NMS threshold')
    parser.add_argument('--output', type=str, default='comparison.jpg',
                       help='Output path (single image) or directory (batch)')
    
    args = parser.parse_args()
    
    if args.image:
        # Single image comparison
        compare_detections(
            args.image, args.model1, args.model2,
            args.score_threshold, args.nms_threshold, args.output
        )
    elif args.test_dir:
        # Batch comparison
        batch_compare(
            args.test_dir, args.model1, args.model2, args.num_images,
            args.score_threshold, args.nms_threshold, args.output
        )
    else:
        print("Error: Please specify either --image or --test_dir")


if __name__ == '__main__':
    main()
