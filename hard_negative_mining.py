"""
Hard Negative Mining for Face Detector

This script runs a trained detector over annotated training images,
collects high-scoring detections that do NOT overlap with any ground-truth
face (IoU < threshold), and saves those crops as negative samples.

Usage example:
    python hard_negative_mining.py \
      --model ./models/face_detector_improved.pth \
      --annotation ./data/wider_face_split/wider_face_train_bbx_gt.txt \
      --image_dir ./data/WIDER_train/images \
      --output_dir ./data/processed_train/negative \
      --score_thresh 0.6 --iou_thresh 0.15 --max_per_image 5 --max_total 5000

Notes:
- Requires model saved with `FaceDetector.save()` (metadata .pkl and .pth)
- Uses `parse_wider_annotation` and `compute_iou_batch` from `utils/data_utils`.
"""
import argparse
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from models.detector import FaceDetector
from utils.data_utils import parse_wider_annotation, compute_iou_batch


def save_negative_crop(image, x, y, w, h, output_dir, img_rel_path, idx):
    full_dir = Path(output_dir) / Path(img_rel_path).parent
    full_dir.mkdir(parents=True, exist_ok=True)
    img_name = Path(img_rel_path).stem
    crop = image[y:y+h, x:x+w]
    if crop.size == 0:
        return False
    out_path = full_dir / f"{img_name}_neg_{idx}.jpg"
    cv2.imwrite(str(out_path), crop)
    return True


def mine_negatives(model_path, annotation_file, image_dir, output_dir,
                   score_thresh=0.6, iou_thresh=0.15, max_per_image=5, max_total=5000,
                   scales=[0.5,0.75,1.0,1.25,1.5], stride=8, max_images=None):
    print("Starting hard negative mining...")
    print(f"Model: {model_path}")
    print(f"Annotation: {annotation_file}")
    print(f"Image dir: {image_dir}")
    print(f"Output negatives: {output_dir}")
    print(f"Score threshold: {score_thresh}, IoU thresh: {iou_thresh}")

    annotations = parse_wider_annotation(annotation_file, filter_clean_only=False)
    image_paths = list(annotations.keys())
    if max_images:
        image_paths = image_paths[:max_images]

    detector = FaceDetector()
    # Try to load full detector (metadata + weights). If metadata is missing,
    # fall back to loading only the .pth weights so we can still mine negatives.
    try:
        detector.load(model_path)
    except FileNotFoundError:
        # Attempt to load weights-only (.pth). This helps when only the weights
        # file exists or when user passed an incorrect path for the metadata.
        from models.cnn_model import SmallCNN
        pth_path = Path(model_path).with_suffix('.pth')
        if pth_path.exists():
            detector.model = SmallCNN(in_channels=3, num_classes=2)
            detector.model.load(str(pth_path))
            detector.trained = True
            print(f"Warning: metadata .pkl not found. Loaded weights from {pth_path}")
        else:
            # Re-raise original error with useful hint
            raise FileNotFoundError(f"Could not find metadata (.pkl) or weights (.pth) for '{model_path}'")

    total_saved = 0
    for img_rel in tqdm(image_paths, desc="Images"):
        if total_saved >= max_total:
            break

        img_path = Path(image_dir) / img_rel
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        gt_boxes = annotations[img_rel][:, :4] if img_rel in annotations else np.zeros((0,4))

        # Run detector with a relatively low score threshold to get candidates
        detections = detector.detect_faces(
            image=image,
            scales=scales,
            stride=stride,
            score_threshold=score_thresh,
            nms_threshold=0.3
        )

        if not detections:
            continue

        saved_this_image = 0
        # For each detection, check IoU with gt. If low IoU, save as negative
        for d in sorted(detections, key=lambda x: x[4], reverse=True):
            if saved_this_image >= max_per_image or total_saved >= max_total:
                break
            x, y, w, h, score = d
            # Ensure integer coords
            x, y, w, h = int(x), int(y), int(w), int(h)
            if x < 0 or y < 0 or w <= 0 or h <= 0:
                continue
            
            if gt_boxes.shape[0] > 0:
                ious = compute_iou_batch(np.array([[x, y, w, h]]), gt_boxes)
                max_iou = float(ious.max())
            else:
                max_iou = 0.0

            if max_iou < iou_thresh:
                # Save crop as negative
                saved = save_negative_crop(image, x, y, w, h, output_dir, img_rel, saved_this_image)
                if saved:
                    saved_this_image += 1
                    total_saved += 1

        # end for detections
    # end for images

    print(f"Mining complete. Total negatives saved: {total_saved}")
    return total_saved


def main():
    parser = argparse.ArgumentParser(description='Hard Negative Mining')
    parser.add_argument('--model', type=str, required=True, help='Path to detector model (without extension)')
    parser.add_argument('--annotation', type=str, required=True, help='WIDER annotation file')
    parser.add_argument('--image_dir', type=str, required=True, help='Base image directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for negative crops')
    parser.add_argument('--score_thresh', type=float, default=0.6, help='Min score to consider')
    parser.add_argument('--iou_thresh', type=float, default=0.15, help='Max IoU with GT to accept as negative')
    parser.add_argument('--max_per_image', type=int, default=5, help='Max negatives per image')
    parser.add_argument('--max_total', type=int, default=5000, help='Max negatives total')
    parser.add_argument('--scales', type=float, nargs='+', default=[0.5,0.75,1.0,1.25,1.5], help='Scales for detection')
    parser.add_argument('--stride', type=int, default=8, help='Sliding window stride')
    parser.add_argument('--max_images', type=int, default=None, help='Max images to process')

    args = parser.parse_args()

    mine_negatives(
        model_path=args.model,
        annotation_file=args.annotation,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        score_thresh=args.score_thresh,
        iou_thresh=args.iou_thresh,
        max_per_image=args.max_per_image,
        max_total=args.max_total,
        scales=args.scales,
        stride=args.stride,
        max_images=args.max_images
    )


if __name__ == '__main__':
    main()
