# Face Detection Training - Preprocessed Dataset Workflow

This guide explains how to use the improved preprocessing pipeline to train a better face detection model.

## Problem Statement

The model was detecting non-face objects (floor, objects, etc.) because it was trained on full images where the model could learn from background features rather than focusing on faces.

## Solution

We preprocess the dataset by:
1. **Cropping individual faces** from images based on WIDER FACE annotations
2. **Extracting hard negative samples** (background regions that don't overlap with faces)
3. **Training on focused face crops** rather than full images

## Workflow

### Step 1: Preprocess Training Data

Extract face crops from the training set:

```powershell
python preprocess_dataset.py --split train --filter_clean_only --min_face_size 20 --target_size 64 --add_context 0.1 --num_negatives 3
```

**Parameters:**
- `--split train`: Process training data
- `--filter_clean_only`: Only use clean faces (no blur, occlusion, unusual pose)
- `--min_face_size 20`: Minimum face size (20x20 pixels)
- `--target_size 64`: Resize all crops to 64x64 pixels
- `--add_context 0.1`: Add 10% context around face bounding box
- `--num_negatives 3`: Extract 3 negative samples per image

**Output:**
- `./data/processed_train/positive/` - Face crops
- `./data/processed_train/negative/` - Non-face background crops

### Step 2: Preprocess Validation Data

Extract face crops from the validation set:

```powershell
python preprocess_dataset.py --split val --filter_clean_only --min_face_size 20 --target_size 64 --add_context 0.1 --num_negatives 3
```

**Output:**
- `./data/processed_val/positive/` - Face crops
- `./data/processed_val/negative/` - Non-face background crops

### Step 3: Train with Preprocessed Data

Train the model using the preprocessed face crops:

```powershell
python train_preprocessed.py --train_dir ./data/processed_train --val_dir ./data/processed_val --balance_classes --augment --augmentation_factor 2 --batch_size 64 --epochs 20 --learning_rate 0.001 --output models/face_detector_improved
```

**Parameters:**
- `--train_dir`: Directory with preprocessed training data
- `--val_dir`: Directory with preprocessed validation data
- `--balance_classes`: Balance positive/negative samples (recommended)
- `--augment`: Apply data augmentation (flip, brightness, rotation, noise)
- `--augmentation_factor 2`: Double the dataset size with augmentation
- `--batch_size 64`: Larger batch size (more stable training)
- `--epochs 20`: Number of training epochs
- `--learning_rate 0.001`: Learning rate
- `--output`: Output model path

### Step 4: Test the Improved Model

Test face detection on an image:

```powershell
python detect.py --model ./models/face_detector_improved.pth --image .\data\WIDER_test\images\0--Parade\0_Parade_marchingband_1_1007.jpg --output result_improved.jpg
```

### Step 5: Evaluate on Test Set

```powershell
python evaluate.py --model ./models/face_detector_improved.pth --annotation ./data/wider_face_split/wider_face_val_bbx_gt.txt --images ./data/WIDER_val/images --output evaluation_results_improved.txt
```

## Advantages of This Approach

### 1. **Focus on Face Features**
- Model learns from actual face regions, not background
- Reduces false positives on floors, walls, objects

### 2. **Better Negative Mining**
- Hard negatives sampled from same images (similar texture/lighting)
- IoU threshold ensures negatives don't overlap with faces

### 3. **Data Augmentation**
- Horizontal flips (faces can appear from any side)
- Brightness/contrast variations (different lighting conditions)
- Slight rotations (faces at different angles)
- Noise injection (robustness to image quality)

### 4. **Faster Training**
- Pre-cropped images load faster
- No need to extract crops during training
- Can process dataset once, train multiple times

### 5. **Better Class Balance**
- Control positive/negative ratio
- Prevent model bias toward one class

## Tips for Best Results

### Preprocessing Tips

1. **Use `--filter_clean_only`** for initial training:
   - Trains on high-quality faces first
   - Better initial model

2. **Add context padding** (`--add_context 0.1-0.2`):
   - Includes some background around face
   - Helps model learn face boundaries
   - Too much context (>0.3) may include distractors

3. **Adjust negative count** (`--num_negatives`):
   - Start with 3 negatives per positive
   - If too many false positives: increase to 5-10
   - If missing faces: decrease to 1-2

### Training Tips

1. **Use data augmentation** (`--augment`):
   - Essential for small datasets
   - Improves generalization

2. **Balance classes** (`--balance_classes`):
   - Prevents model bias
   - Better precision/recall trade-off

3. **Adjust learning rate**:
   - Start with 0.001
   - If loss plateaus: decrease to 0.0001
   - If loss oscillates: decrease to 0.0005

4. **Monitor validation loss**:
   - Should decrease steadily
   - If it increases: reduce learning rate or add regularization

### Testing Parameters

Adjust detection thresholds in `detect.py`:
- `--score_threshold`: Lower (0.3-0.4) for more detections
- `--nms_threshold`: Lower (0.2-0.25) for fewer overlapping boxes

## Quick Start Example

Process a small subset for testing (faster):

```powershell
# Preprocess 100 training images
python preprocess_dataset.py --split train --max_images 100 --filter_clean_only --target_size 64

# Preprocess 20 validation images
python preprocess_dataset.py --split val --max_images 20 --filter_clean_only --target_size 64

# Train quickly (10 epochs, no augmentation)
python train_preprocessed.py --train_dir ./data/processed_train --val_dir ./data/processed_val --balance_classes --epochs 10 --output models/test_model

# Test
python detect.py --model ./models/test_model.pth --image .\data\WIDER_test\images\0--Parade\0_Parade_marchingband_1_1007.jpg --output result_test.jpg
```

## Expected Improvements

With preprocessed data, you should see:

1. **Fewer False Positives**: Less detection of floors, walls, objects
2. **Better Precision**: Higher percentage of correct face detections
3. **More Consistent Results**: Less variation across different images
4. **Faster Convergence**: Model learns faster with focused data

## Troubleshooting

### Model still detects non-face objects
- Increase `--num_negatives` to 5-10
- Add more diverse negative samples
- Lower `--score_threshold` in detection

### Model misses many faces
- Reduce `--filter_clean_only` (include more face variations)
- Increase `--add_context` to 0.2
- Lower `--min_face_size` to include smaller faces
- Adjust `--score_threshold` in detection to lower value

### Training loss not decreasing
- Reduce learning rate
- Check data balance (use `--balance_classes`)
- Increase batch size
- Add more data or augmentation

### Out of memory during training
- Reduce `--batch_size` (try 32 or 16)
- Reduce `--max_train_positives` and `--max_train_negatives`
- Don't use augmentation or reduce `--augmentation_factor`

## File Structure After Preprocessing

```
data/
  processed_train/
    positive/
      0--Parade/
        0_Parade_marchingband_1_1007_face_0.jpg
        0_Parade_marchingband_1_1007_face_1.jpg
        ...
      1--Handshaking/
        ...
    negative/
      0--Parade/
        0_Parade_marchingband_1_1007_neg_0.jpg
        0_Parade_marchingband_1_1007_neg_1.jpg
        ...
      1--Handshaking/
        ...
  processed_val/
    positive/
      ...
    negative/
      ...
```

Each face crop is saved as a separate image file, making training more efficient and focused.
