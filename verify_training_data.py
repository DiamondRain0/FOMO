"""
Verify training data is correctly prepared
"""
import numpy as np
import matplotlib.pyplot as plt
import cv2

# Load data
print("Loading training data...")
x_train = np.load('x_train.npy')
y_train = np.load('y_train.npy')

print(f"\n{'='*60}")
print("DATA STATISTICS")
print(f"{'='*60}")
print(f"x_train shape: {x_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"x_train dtype: {x_train.dtype}")
print(f"y_train dtype: {y_train.dtype}")
print(f"x_train range: [{x_train.min():.4f}, {x_train.max():.4f}]")
print(f"y_train unique values: {np.unique(y_train)}")

# Label distribution
total_pixels = y_train.size
background_pixels = np.sum(y_train == 0)
fruitfly_pixels = np.sum(y_train == 1)

print(f"\n📊 LABEL DISTRIBUTION:")
print(f"  Total grid cells: {total_pixels:,}")
print(f"  Background (0): {background_pixels:,} ({100*background_pixels/total_pixels:.2f}%)")
print(f"  Fruit Fly (1): {fruitfly_pixels:,} ({100*fruitfly_pixels/total_pixels:.2f}%)")

if fruitfly_pixels == 0:
    print("\n❌ ERROR: No fruit fly labels found!")
    print("   Check your prepare_data.py - bounding boxes might not be processed correctly")
    exit(1)

# Check per-image statistics
print(f"\n📋 PER-IMAGE STATISTICS:")
fruits_per_image = np.sum(y_train, axis=(1, 2))
print(f"  Images with 0 fruit flies: {np.sum(fruits_per_image == 0)}")
print(f"  Images with 1+ fruit flies: {np.sum(fruits_per_image > 0)}")
print(f"  Max fruit flies in one image: {fruits_per_image.max()}")
print(f"  Mean fruit flies per image: {fruits_per_image.mean():.2f}")

# Visualize a few samples
print(f"\n🖼️  VISUALIZING SAMPLES...")
fig, axes = plt.subplots(3, 3, figsize=(12, 12))
fig.suptitle('Training Data Verification', fontsize=16)

# Find images with fruit flies
images_with_flies = np.where(fruits_per_image > 0)[0]

if len(images_with_flies) == 0:
    print("❌ No images with fruit flies found!")
    exit(1)

for idx, ax_row in enumerate(axes):
    if idx >= len(images_with_flies):
        break
    
    sample_idx = images_with_flies[idx]
    
    # Original image
    img = x_train[sample_idx]
    label = y_train[sample_idx]
    
    # Left: Original image
    ax_row[0].imshow(img)
    ax_row[0].set_title(f'Sample {sample_idx}: Original Image')
    ax_row[0].axis('off')
    
    # Middle: Label grid
    ax_row[1].imshow(label, cmap='hot', interpolation='nearest')
    ax_row[1].set_title(f'Label Grid ({np.sum(label)} fruit flies)')
    ax_row[1].axis('off')
    
    # Add grid lines
    for i in range(label.shape[0] + 1):
        ax_row[1].axhline(i - 0.5, color='white', linewidth=0.5, alpha=0.3)
    for j in range(label.shape[1] + 1):
        ax_row[1].axvline(j - 0.5, color='white', linewidth=0.5, alpha=0.3)
    
    # Right: Overlay
    img_display = (img * 255).astype(np.uint8).copy()
    
    # Draw boxes on the overlay
    for y in range(label.shape[0]):
        for x in range(label.shape[1]):
            if label[y, x] == 1:
                # Each grid cell is 8x8 pixels
                top_left = (x * 8, y * 8)
                bottom_right = ((x + 1) * 8, (y + 1) * 8)
                cv2.rectangle(img_display, top_left, bottom_right, (0, 255, 0), 1)
                # Draw center point
                center = (x * 8 + 4, y * 8 + 4)
                cv2.circle(img_display, center, 2, (255, 0, 0), -1)
    
    ax_row[2].imshow(img_display)
    ax_row[2].set_title('Overlay (green boxes = labels)')
    ax_row[2].axis('off')

plt.tight_layout()
plt.savefig('training_data_verification.png', dpi=150, bbox_inches='tight')
print(f"✅ Saved visualization to: training_data_verification.png")

# Summary
print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")

if fruitfly_pixels < 100:
    print("⚠️  WARNING: Very few fruit fly labels!")
    print("   You might need more training data")
elif fruitfly_pixels / total_pixels < 0.01:
    print("⚠️  WARNING: Severe class imbalance!")
    print("   Consider using class weights in training")
else:
    print("✅ Data looks good!")

print(f"\nData is ready for training.")
print(f"Next step: Run train_fomo_fixed.py")