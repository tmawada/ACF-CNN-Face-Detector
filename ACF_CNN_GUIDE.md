# ACF + CNN Face Detection Guide

## What is ACF + CNN?

This is a **hybrid approach** combining:
1. **ACF (Aggregate Channel Features)** - Handcrafted features from computer vision
2. **CNN (Convolutional Neural Network)** - Learned features from deep learning

### ACF Features (10 channels):
- **3 LUV color channels** - Better than RGB for face detection
- **1 Gradient magnitude** - Edge strength
- **6 Gradient orientations** - Edge directions (0°, 60°, 120°, 180°, 240°, 300°)

### Why ACF + CNN?
- **ACF provides structured features** that focus on edges and color patterns
- **CNN learns to combine** these features for robust classification
- **Better than pure ACF** (uses learning instead of hand-tuned thresholds)
- **More robust than pure CNN** (ACF features are invariant to certain variations)

---

## Training ACF + CNN Model

### Step 1: Use Existing Preprocessed Data
If you already preprocessed data, you can use it directly:

```powershell
python train_acf_cnn.py --train_dir ./data/processed_train --val_dir ./data/processed_val --balance_classes --augment --batch_size 32 --epochs 20 --learning_rate 0.001 --output models/acf_cnn_detector
```

**Note:** ACF extraction adds overhead, so:
- Training will be slower (ACF extraction happens during training)
- Use smaller batch sizes (32 instead of 64) if memory is limited
- Consider smaller dataset first to test

### Step 2: Quick Test (Small Dataset)
```powershell
# Train on subset
python train_acf_cnn.py --train_dir ./data/processed_train --val_dir ./data/processed_val --max_train_positives 1000 --max_train_negatives 1000 --balance_classes --batch_size 32 --epochs 10 --output models/acf_cnn_test
```

---

## Detection with ACF + CNN

### Basic Detection
```powershell
python detect_acf.py --model models/acf_cnn_detector.pth --image test.jpg --output result.jpg
```

### Adjusted for Big Faces
```powershell
python detect_acf.py --model models/acf_cnn_detector.pth --image test.jpg --scales 0.25 0.5 0.75 1.0 --score_threshold 0.6 --output result.jpg
```

### High Precision (Fewer False Positives)
```powershell
python detect_acf.py --model models/acf_cnn_detector.pth --image test.jpg --score_threshold 0.7 --stride 16 --output result.jpg
```

---

## Testing ACF Features

You can visualize ACF features to understand what they capture:

```powershell
python models/acf_features.py test_image.jpg
```

This creates `acf_visualization.png` showing all 10 ACF channels.

---

## Performance Comparison

### Pure CNN (Original)
- **Pros:** Fast training, fast inference
- **Cons:** May learn background patterns, needs lots of data

### ACF + CNN (Hybrid)
- **Pros:** More robust features, better generalization, less sensitive to backgrounds
- **Cons:** Slower (ACF extraction overhead)

### When to Use ACF + CNN:
- ✅ Small dataset
- ✅ Need robustness to lighting/color variations
- ✅ Want to reduce false positives on backgrounds
- ✅ Have time for slower but more robust detection

### When to Use Pure CNN:
- ✅ Large dataset available
- ✅ Need real-time performance
- ✅ Have GPU acceleration
- ✅ Can retrain easily with hard negatives

---

## Expected Results

### ACF + CNN Should:
- ✅ Better handle lighting variations (LUV color space)
- ✅ Focus on edges/structure (gradient features)
- ✅ Less confused by textures (orientation features)
- ✅ Better generalize with small data

### Training Time Comparison:
- **Pure CNN:** ~30 min (1000 images, 20 epochs)
- **ACF + CNN:** ~60 min (1000 images, 20 epochs)
  - Extra time for ACF extraction during training

### Detection Time Comparison:
- **Pure CNN:** ~2 sec per image
- **ACF + CNN:** ~5 sec per image
  - Extra time for ACF extraction per scale

---

## Quick Start Commands

### 1. Train ACF + CNN (Quick Test)
```powershell
python train_acf_cnn.py --train_dir ./data/processed_train --val_dir ./data/processed_val --max_train_positives 500 --max_train_negatives 500 --balance_classes --batch_size 32 --epochs 10 --output models/acf_test
```

### 2. Test Detection
```powershell
python detect_acf.py --model models/acf_test.pth --image .\data\WIDER_test\images\0--Parade\0_Parade_marchingband_1_9.jpg --output result_acf.jpg
```

### 3. Compare with Pure CNN
```powershell
# Pure CNN
python detect.py --model models/face_detector_improved.pth --image test.jpg --output result_cnn.jpg

# ACF + CNN
python detect_acf.py --model models/acf_test.pth --image test.jpg --output result_acf.jpg
```

---

## Troubleshooting

### Issue: Training is very slow
**Solution:** 
- Reduce dataset size with `--max_train_positives 1000`
- Use smaller batch size `--batch_size 16`
- Train for fewer epochs first `--epochs 10`

### Issue: Out of memory
**Solution:**
- Reduce batch size `--batch_size 16` or `--batch_size 8`
- Limit dataset size
- Close other applications

### Issue: Still detecting floors/objects
**Solution:**
- Increase score threshold `--score_threshold 0.7`
- Use larger stride `--stride 16`
- Retrain with more negative samples

### Issue: Missing faces
**Solution:**
- Add appropriate scales for face sizes
- Lower score threshold `--score_threshold 0.4`
- Use smaller stride `--stride 4`

---

## Architecture Details

### ACF Feature Extractor:
```
RGB Image (H, W, 3)
    ↓
LUV Conversion → L, U, V channels
    ↓
Gradient Computation → Magnitude + Orientation
    ↓
Orientation Binning → 6 orientation channels
    ↓
10-Channel ACF Features (H, W, 10)
```

### CNN Classifier:
```
ACF Input (10, 64, 64)
    ↓
Conv2d(10→32) + ReLU + MaxPool
    ↓
Conv2d(32→64) + ReLU + MaxPool
    ↓
Conv2d(64→128) + ReLU + AdaptiveAvgPool
    ↓
Flatten → Linear(2048→256) + ReLU + Dropout
    ↓
Linear(256→2) → [non-face, face]
```

---

## Recommendation

Given your "floor detection" problem:

**Option 1: Fix Pure CNN (Recommended)**
- Faster to train and test
- Retrain with more hard negatives:
  ```powershell
  python preprocess_dataset.py --split train --num_negatives 10
  python train_preprocessed.py --balance_classes --augment --epochs 20
  ```

**Option 2: Try ACF + CNN (If Option 1 Fails)**
- More robust to backgrounds
- Train with current preprocessed data:
  ```powershell
  python train_acf_cnn.py --train_dir ./data/processed_train --val_dir ./data/processed_val --balance_classes --batch_size 32 --epochs 15 --output models/acf_detector
  ```

**Option 3: Hybrid Approach**
- Train both models
- Use ACF + CNN for difficult cases
- Use Pure CNN for fast/easy cases

Try Option 1 first (faster). If still getting floor detections, try Option 2!
