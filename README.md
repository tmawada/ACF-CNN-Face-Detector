# Clean CNN Face Detector

A clean, modular implementation of face detection using a small CNN architecture with IoU-based validation.

## Features

- **Small CNN Architecture**: 3 convolutional blocks + 2 fully connected layers
- **IoU-based Validation**: Uses IoU ≥ 0.5 for matching predictions to ground truth
- **Multi-scale Detection**: Sliding window detection across multiple image scales
- **Non-Maximum Suppression**: Removes duplicate detections
- **WIDER Face Dataset**: Supports WIDER Face annotation format with clean face filtering

## Architecture

**SmallCNN** (models/cnn_model.py):
```
Input: 36x36 RGB image
├── Conv Block 1: 3 → 32 channels (3x3 kernel, ReLU, MaxPool 2x2)
├── Conv Block 2: 32 → 64 channels (3x3 kernel, ReLU, MaxPool 2x2)
├── Conv Block 3: 64 → 128 channels (3x3 kernel, ReLU, AdaptiveAvgPool 4x4)
├── Flatten: 128 * 4 * 4 = 2048 features
├── FC1: 2048 → 256 (ReLU)
└── FC2: 256 → 2 (face vs non-face)
```

## Installation

### Requirements
```bash
pip install torch torchvision opencv-python numpy tqdm scikit-learn
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

### Python Version
- Python 3.8+
- PyTorch 2.0+

## Usage

### 1. Training

Train a face detector on WIDER Face dataset:

```bash
python train.py \
  --train_annotation ../data/wider_face_split/wider_face_train_bbx_gt.txt \
  --train_image_dir ../data/WIDER_train/images \
  --val_annotation ../data/wider_face_split/wider_face_val_bbx_gt.txt \
  --val_image_dir ../data/WIDER_val/images \
  --output_dir ../models \
  --model_name face_detector_cnn \
  --epochs 50 \
  --batch_size 64 \
  --lr 0.001
```

**Key Parameters:**
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Training batch size (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--patience`: Early stopping patience (default: 10)
- `--num_train_samples`: Max training samples (default: 50,000)
- `--num_val_samples`: Max validation samples (default: 10,000)

### 2. Detection

Detect faces in a single image:

```bash
python detect.py \
  --model ../models/face_detector_cnn \
  --image test_image.jpg \
  --output result.jpg \
  --score_threshold 0.5
```

**Key Parameters:**
- `--score_threshold`: Minimum confidence score (default: 0.5)
- `--nms_threshold`: NMS IoU threshold (default: 0.3)
- `--stride`: Sliding window stride (default: 8)
- `--scales`: Multi-scale pyramid (default: [0.5, 0.75, 1.0, 1.25, 1.5])

### 3. Evaluation

Evaluate on WIDER Face validation set with IoU-based metrics:

```bash
python evaluate.py \
  --model ../models/face_detector_cnn \
  --annotation ../data/wider_face_split/wider_face_val_bbx_gt.txt \
  --image_dir ../data/WIDER_val/images \
  --iou_threshold 0.5 \
  --score_threshold 0.5
```

**Metrics Computed:**
- True Positives (TP): Detections with IoU ≥ threshold
- False Positives (FP): Detections with IoU < threshold
- False Negatives (FN): Missed ground truth faces
- Precision: TP / (TP + FP)
- Recall: TP / (TP + FN)
- F1 Score: 2 * (Precision * Recall) / (Precision + Recall)

## Project Structure

```
New ACF/
├── models/
│   ├── cnn_model.py         # SmallCNN neural network
│   └── detector.py          # FaceDetector wrapper class
├── utils/
│   ├── data_utils.py        # Data loading and preprocessing
│   └── visualization.py     # Detection visualization
├── train.py                 # Training script
├── detect.py                # Single image inference
├── evaluate.py              # Batch evaluation
├── README.md                # This file
└── requirements.txt         # Python dependencies
```

## Code Overview

### Models

**SmallCNN** (`models/cnn_model.py`):
- Lightweight CNN for 36x36 face classification
- Methods: `train_model()`, `predict()`, `save()`, `load()`
- Includes training loop with validation and early stopping

**FaceDetector** (`models/detector.py`):
- High-level interface for face detection
- Methods: `train()`, `detect_faces()`, `save()`, `load()`
- Implements multi-scale sliding window with NMS

### Utilities

**Data Utils** (`utils/data_utils.py`):
- `parse_wider_annotation()`: Parse WIDER Face annotations
- `extract_training_samples()`: Extract positive/negative samples
- `prepare_dataset()`: End-to-end dataset preparation
- `compute_iou_batch()`: Vectorized IoU computation

**Visualization** (`utils/visualization.py`):
- `draw_detections()`: Draw bounding boxes on images
- `save_detections()`: Save visualization to file
- `show_detections()`: Interactive display

## Data Format

### WIDER Face Annotation Format
```
<image_path>
<num_faces>
<x1> <y1> <w1> <h1> <blur> <expression> <illumination> <invalid> <occlusion> <pose>
<x2> <y2> <w2> <h2> <blur> <expression> <illumination> <invalid> <occlusion> <pose>
...
```

### Clean Face Filter
During training, faces are filtered to only include "clean" faces:
- Valid bounding box (not marked invalid)
- Minimal blur
- Minimal occlusion
- Reasonable pose

## Training Details

**Loss Function:**
- CrossEntropyLoss with class weights (handles imbalanced data)

**Optimizer:**
- Adam with learning rate 0.001

**Data Augmentation:**
- Random horizontal flip
- Multi-scale training

**Early Stopping:**
- Based on F-beta score (beta=2.0, favors recall)
- Patience: 10 epochs

**Gradient Clipping:**
- Max norm: 1.0

## Performance Tips

1. **Adjust Score Threshold**: Lower threshold (0.3-0.5) for more detections, higher (0.6-0.8) for fewer false positives

2. **Multi-scale Detection**: More scales = better recall but slower. Try [0.75, 1.0, 1.25] for faster inference

3. **Stride**: Smaller stride (4) = better recall, larger stride (16) = faster inference

4. **Training Data**: Use more training samples (`--num_train_samples 100000`) for better accuracy

5. **Class Weights**: Adjust if dealing with severe class imbalance

## Troubleshooting

**Low Recall (Missing faces):**
- Lower score threshold
- Add more scales to multi-scale detection
- Reduce sliding window stride
- Train with more positive samples

**High False Positives:**
- Increase score threshold
- Adjust NMS threshold
- Train with more negative samples

**Model Collapsed (All predictions same class):**
- Check class weights
- Reduce learning rate
- Increase training data diversity
- Check data loading correctness

## License

This project is for educational purposes.

## Acknowledgments

- WIDER Face Dataset: http://shuoyang1213.me/WIDERFACE/
- PyTorch: https://pytorch.org/
