"""
Detect Faces in Image

Simple face detection script using trained SmallCNN detector.
"""
import sys
sys.path.append('.')

import argparse
import cv2

from models.detector import FaceDetector
from utils.visualization import save_detections, show_detections


def main():
    parser = argparse.ArgumentParser(description='Detect faces in image')
    
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model (without extension)')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save result (None = display only)')
    
    # Detection parameters
    parser.add_argument('--score_threshold', type=float, default=0.5,
                       help='Minimum confidence score (default: 0.5)')
    parser.add_argument('--nms_threshold', type=float, default=0.3,
                       help='NMS IoU threshold (default: 0.3)')
    parser.add_argument('--stride', type=int, default=8,
                       help='Sliding window stride (default: 8)')
    parser.add_argument('--scales', type=float, nargs='+',
                       default=[0.5, 0.75, 1.0, 1.25, 1.5],
                       help='Multi-scale pyramid scales')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Inference batch size (default: 64)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("Face Detection")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Score threshold: {args.score_threshold}")
    print(f"  NMS threshold: {args.nms_threshold}")
    print(f"  Stride: {args.stride}")
    print(f"  Scales: {args.scales}")
    print()
    
    # Load detector
    print("Loading model...")
    detector = FaceDetector()
    detector.load(args.model)
    
    # Load image
    print(f"Loading image: {args.image}")
    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: Could not load image {args.image}")
        return
    
    print(f"Image size: {image.shape[1]}x{image.shape[0]}")
    
    # Detect faces
    print("\nDetecting faces...")
    detections = detector.detect_faces(
        image=image,
        scales=args.scales,
        stride=args.stride,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
        batch_size=args.batch_size
    )
    
    print(f"\nDetected {len(detections)} faces")
    
    # Print detections
    for i, (x, y, w, h, score) in enumerate(detections, 1):
        print(f"  Face {i}: x={x}, y={y}, w={w}, h={h}, score={score:.3f}")
    
    # Save or display result
    if args.output:
        save_detections(image, detections, args.output)
    else:
        show_detections(image, detections)


if __name__ == '__main__':
    main()
