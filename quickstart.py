"""
Quick Start Script for Improved Face Detection Training

This script automates the entire workflow:
1. Test preprocessing on a small subset
2. Preprocess full training data
3. Preprocess validation data
4. Train improved model
5. Test and compare with original model

Run this to get started quickly!
"""
import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    """Run a command and print status."""
    print("\n" + "="*80)
    print(description)
    print("="*80)
    print(f"Command: {cmd}\n")
    
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0:
        print(f"\n❌ Error: {description} failed!")
        return False
    else:
        print(f"\n✓ {description} completed successfully!")
        return True


def main():
    print("""
    ╔═══════════════════════════════════════════════════════════════════════╗
    ║                                                                       ║
    ║     Face Detection Training - Improved Preprocessing Workflow        ║
    ║                                                                       ║
    ║  This script will guide you through the complete training process    ║
    ║  with preprocessed face crops to improve model performance.          ║
    ║                                                                       ║
    ╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Check if data exists
    data_path = Path('./data/wider_face_split/wider_face_train_bbx_gt.txt')
    if not data_path.exists():
        print("❌ Error: WIDER FACE dataset not found!")
        print("Please ensure the dataset is in ./data/ directory")
        return
    
    print("\nSelect workflow option:")
    print("1. Quick Test (5 images, ~2 minutes)")
    print("2. Small Dataset (100 training images, ~10 minutes)")
    print("3. Medium Dataset (1000 training images, ~1 hour)")
    print("4. Full Dataset (all images, several hours)")
    print("5. Custom")
    print("0. Exit")
    
    choice = input("\nEnter your choice (0-5): ").strip()
    
    if choice == '0':
        print("Exiting...")
        return
    
    # Set parameters based on choice
    if choice == '1':
        max_train = 5
        max_val = 3
        epochs = 5
        batch_size = 16
        augment_flag = ""
    elif choice == '2':
        max_train = 100
        max_val = 20
        epochs = 10
        batch_size = 32
        augment_flag = "--augment --augmentation_factor 2"
    elif choice == '3':
        max_train = 1000
        max_val = 200
        epochs = 15
        batch_size = 64
        augment_flag = "--augment --augmentation_factor 2"
    elif choice == '4':
        max_train = None
        max_val = None
        epochs = 20
        batch_size = 64
        augment_flag = "--augment --augmentation_factor 3"
    else:
        print("\nCustom Configuration:")
        max_train = input("Max training images (press Enter for all): ").strip()
        max_train = int(max_train) if max_train else None
        max_val = input("Max validation images (press Enter for all): ").strip()
        max_val = int(max_val) if max_val else None
        epochs = int(input("Number of epochs (default 20): ").strip() or "20")
        batch_size = int(input("Batch size (default 64): ").strip() or "64")
        use_augment = input("Use data augmentation? (y/n, default y): ").strip().lower()
        augment_flag = "--augment --augmentation_factor 2" if use_augment != 'n' else ""
    
    # Build commands
    max_train_flag = f"--max_images {max_train}" if max_train else ""
    max_val_flag = f"--max_images {max_val}" if max_val else ""
    
    steps = []
    
    # Step 1: Test preprocessing (optional for quick validation)
    if choice == '1':
        steps.append((
            "python test_preprocessing.py",
            "Testing preprocessing on 5 images"
        ))
    
    # Step 2: Preprocess training data
    steps.append((
        f"python preprocess_dataset.py --split train {max_train_flag} --filter_clean_only --min_face_size 20 --target_size 64 --add_context 0.1 --num_negatives 3",
        "Preprocessing training data"
    ))
    
    # Step 3: Preprocess validation data
    steps.append((
        f"python preprocess_dataset.py --split val {max_val_flag} --filter_clean_only --min_face_size 20 --target_size 64 --add_context 0.1 --num_negatives 3",
        "Preprocessing validation data"
    ))
    
    # Step 4: Train model
    steps.append((
        f"python train_preprocessed.py --train_dir ./data/processed_train --val_dir ./data/processed_val --balance_classes {augment_flag} --batch_size {batch_size} --epochs {epochs} --learning_rate 0.001 --output models/face_detector_improved",
        "Training improved model"
    ))
    
    # Step 5: Test detection
    test_image = r".\data\WIDER_test\images\0--Parade\0_Parade_marchingband_1_1007.jpg"
    if Path(test_image).exists():
        steps.append((
            f"python detect.py --model ./models/face_detector_improved.pth --image {test_image} --output result_improved.jpg",
            "Testing improved model"
        ))
    
    # Execute steps
    print("\n" + "="*80)
    print(f"Starting workflow with {len(steps)} steps...")
    print("="*80)
    
    for i, (cmd, description) in enumerate(steps, 1):
        print(f"\n[Step {i}/{len(steps)}]")
        success = run_command(cmd, description)
        if not success:
            print(f"\n❌ Workflow stopped at step {i}")
            retry = input("\nRetry this step? (y/n): ").strip().lower()
            if retry == 'y':
                success = run_command(cmd, description)
                if not success:
                    print("\n❌ Step failed again. Exiting...")
                    return
            else:
                return
    
    # Summary
    print("\n" + "="*80)
    print("✓ Workflow Complete!")
    print("="*80)
    print("\nWhat was done:")
    print("  1. ✓ Preprocessed training data → ./data/processed_train/")
    print("  2. ✓ Preprocessed validation data → ./data/processed_val/")
    print("  3. ✓ Trained improved model → ./models/face_detector_improved.pth")
    print("  4. ✓ Tested on sample image → result_improved.jpg")
    
    print("\nNext steps:")
    print("  • View result_improved.jpg to see detection results")
    print("  • Compare with original model:")
    print("    python compare_models.py --model1 ./models/face_detector_cnn.pth --model2 ./models/face_detector_improved.pth --test_dir ./data/WIDER_test/images/0--Parade")
    print("  • Evaluate on full validation set:")
    print("    python evaluate.py --model ./models/face_detector_improved.pth --annotation ./data/wider_face_split/wider_face_val_bbx_gt.txt --images ./data/WIDER_val/images")
    
    print("\nFor more information, see PREPROCESSING_GUIDE.md")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nWorkflow interrupted by user. Exiting...")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        print("Please check the error message and try again.")
