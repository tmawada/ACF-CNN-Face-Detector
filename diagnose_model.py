"""
Diagnose Model Performance

This script helps diagnose why the model is detecting too many false positives.
It shows detection score distributions and helps tune thresholds.
"""
import sys
sys.path.append('.')

import argparse
import cv2
import numpy as np
from pathlib import Path
from models.detector import FaceDetector


def analyze_detections(image_path, model_path, stride=8, scales=[0.5, 0.75, 1.0, 1.25, 1.5]):
    """
    Analyze detection scores to find optimal threshold.
    """
    print("="*80)
    print("Model Diagnostics")
    print("="*80)
    
    # Load model
    print("\nLoading model...")
    detector = FaceDetector()
    detector.load(model_path)
    
    # Load image
    print(f"Loading image: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image")
        return
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Detect with very low threshold to get all candidates
    print("\nDetecting with low threshold (0.1) to analyze score distribution...")
    detections_low = detector.detect_faces(
        image=image,
        scales=scales,
        stride=stride,
        score_threshold=0.1,
        nms_threshold=0.3,
        batch_size=64
    )

    if not detections_low or len(detections_low) == 0:
        print("No detections found even with low threshold!")
        return

    # detections are returned as a list of (x, y, w, h, score)
    scores_low = np.array([d[4] for d in detections_low])
    
    print(f"\nFound {len(scores_low)} detections with threshold 0.1")
    print(f"\nScore Statistics:")
    print(f"  Min score:    {scores_low.min():.4f}")
    print(f"  Max score:    {scores_low.max():.4f}")
    print(f"  Mean score:   {scores_low.mean():.4f}")
    print(f"  Median score: {np.median(scores_low):.4f}")
    print(f"  Std dev:      {scores_low.std():.4f}")
    
    # Show distribution
    print(f"\nScore Distribution:")
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for thresh in thresholds:
        count = (scores_low >= thresh).sum()
        percentage = (count / len(scores_low)) * 100
        print(f"  >= {thresh:.1f}: {count:4d} detections ({percentage:5.1f}%)")
    
    # Test different thresholds
    print(f"\n" + "="*80)
    print("Testing Different Thresholds")
    print("="*80)
    
    test_thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    results = []
    
    for thresh in test_thresholds:
        detections = detector.detect_faces(
            image=image,
            scales=scales,
            stride=stride,
            score_threshold=thresh,
            nms_threshold=0.3,
            batch_size=64
        )
        count = len(detections) if detections is not None else 0
        results.append((thresh, count))
        print(f"Threshold {thresh:.1f}: {count:3d} detections")
    
    # Recommendations
    print(f"\n" + "="*80)
    print("Recommendations")
    print("="*80)
    
    if scores_low.max() < 0.6:
        print("⚠️  Low confidence scores detected!")
        print("   Model may need retraining with:")
        print("   - More negative samples (--num_negatives 5-10)")
        print("   - Better class balancing (--balance_classes)")
        print("   - More training epochs")
    
    if len(scores_low) > 50:
        print("⚠️  Too many detections!")
        print("   Try these approaches:")
        print(f"   1. Increase score threshold to 0.7-0.9")
        print(f"   2. Decrease stride to 16 or 32 (fewer windows)")
        print(f"   3. Use fewer scales (e.g., [0.75, 1.0, 1.25])")
        print(f"   4. Retrain with more hard negatives")
    
    # Suggest optimal threshold
    optimal_thresh = 0.5
    for thresh, count in results:
        if count <= 20:  # Reasonable number of detections
            optimal_thresh = thresh
            break
    
    print(f"\n💡 Suggested threshold: {optimal_thresh}")
    print(f"\nTo use this threshold:")
    print(f"  python detect.py --model {model_path} --image <image> --score_threshold {optimal_thresh} --output result.jpg")


def compare_thresholds(image_path, model_path, thresholds=[0.5, 0.7, 0.9]):
    """
    Create visual comparison of different thresholds.
    """
    print("\n" + "="*80)
    print("Visual Comparison")
    print("="*80)
    
    # Load model
    detector = FaceDetector()
    detector.load(model_path)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        return
    
    outputs = []
    
    for thresh in thresholds:
        print(f"\nDetecting with threshold {thresh}...")
        detections = detector.detect_faces(
            image=image,
            score_threshold=thresh,
            nms_threshold=0.3
        )

        # Draw detections
        img_copy = image.copy()
        if detections:
            for d in detections:
                x, y, w, h, score = d
                x, y, w, h = map(int, (x, y, w, h))
                cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(img_copy, f'{score:.2f}', (x, y-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Add label
        det_count = len(detections) if detections is not None else 0
        cv2.putText(img_copy, f'Threshold: {thresh} ({det_count} detections)',
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        outputs.append(img_copy)
        print(f"  Detected {det_count} faces")
    
    # Combine images
    if len(outputs) > 0:
        combined = np.hstack(outputs) if len(outputs) <= 3 else np.vstack([
            np.hstack(outputs[:len(outputs)//2]),
            np.hstack(outputs[len(outputs)//2:])
        ])
        
        output_path = 'threshold_comparison.jpg'
        cv2.imwrite(output_path, combined)
        print(f"\nComparison saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Diagnose Model Performance')
    
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to test image')
    parser.add_argument('--visual', action='store_true',
                       help='Create visual comparison of thresholds')
    parser.add_argument('--thresholds', type=float, nargs='+',
                       default=[0.5, 0.7, 0.9],
                       help='Thresholds to test for visual comparison')
    
    args = parser.parse_args()
    
    # Analyze detections
    analyze_detections(args.image, args.model)
    
    # Visual comparison
    if args.visual:
        compare_thresholds(args.image, args.model, args.thresholds)


if __name__ == '__main__':
    main()
