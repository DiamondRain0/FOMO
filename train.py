import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models
import json
from pathlib import Path

# Focal Loss for severe class imbalance
class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        weight = self.alpha * tf.pow(1 - y_pred, self.gamma)
        focal_loss = weight * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(focal_loss, axis=-1))

# Custom augmentation that handles both images AND labels
def augment_sample(image, label):
    """
    Augment both image and label grid together
    """
    # Random horizontal flip
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        label = tf.reverse(label, axis=[1])  # Flip label grid horizontally
    
    # Random vertical flip
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_up_down(image)
        label = tf.reverse(label, axis=[0])  # Flip label grid vertically
    
    # Random rotation (90, 180, 270 degrees)
    k = tf.random.uniform((), 0, 4, dtype=tf.int32)
    image = tf.image.rot90(image, k)
    # For 2D label, use transpose for 90° rotation
    label = tf.expand_dims(label, -1)  # Add channel dim (12, 12) -> (12, 12, 1)
    label = tf.image.rot90(label, k)
    label = tf.squeeze(label, -1)  # Remove channel dim (12, 12, 1) -> (12, 12)
    
    # Color augmentation (doesn't affect labels)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    # Random noise
    if tf.random.uniform(()) > 0.5:
        noise = tf.random.normal(shape=tf.shape(image), mean=0.0, stddev=0.02)
        image = image + noise
        image = tf.clip_by_value(image, 0.0, 1.0)
    
    return image, label

# Create augmented dataset
def create_augmented_dataset(x_data, y_data, augment_factor=5):
    """
    Create augmented dataset by applying transformations
    augment_factor: how many augmented versions per original image
    """
    print(f"\nCreating {augment_factor}x augmented dataset...")
    
    x_augmented = [x_data]
    y_augmented = [y_data]
    
    for i in range(augment_factor):
        print(f"  Augmentation round {i+1}/{augment_factor}...")
        x_aug = []
        y_aug = []
        
        for img, lbl in zip(x_data, y_data):
            # Apply augmentation
            img_aug, lbl_aug = augment_sample(
                tf.constant(img), 
                tf.constant(lbl)
            )
            x_aug.append(img_aug.numpy())
            y_aug.append(lbl_aug.numpy())
        
        x_augmented.append(np.array(x_aug))
        y_augmented.append(np.array(y_aug))
    
    x_final = np.concatenate(x_augmented, axis=0)
    y_final = np.concatenate(y_augmented, axis=0)
    
    print(f"  Original dataset: {x_data.shape[0]} samples")
    print(f"  Augmented dataset: {x_final.shape[0]} samples")
    
    return x_final, y_final

# Load Data
print("Loading data...")
x_train = np.load('x_train.npy')
y_train = np.load('y_train.npy')

print(f"x_train shape: {x_train.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_train unique values: {np.unique(y_train)}")

# Normalize if needed
if x_train.max() > 1.0:
    x_train = x_train.astype(np.float32) / 255.0

# Check label distribution
print(f"\nOriginal label distribution:")
print(f"  Background pixels (0): {np.sum(y_train == 0)}")
print(f"  Fruit fly pixels (1): {np.sum(y_train == 1)}")

# AUGMENT THE DATA!
x_train_aug, y_train_aug = create_augmented_dataset(x_train, y_train, augment_factor=5)

print(f"\nAugmented label distribution:")
print(f"  Background pixels (0): {np.sum(y_train_aug == 0)}")
print(f"  Fruit fly pixels (1): {np.sum(y_train_aug == 1)}")

# Convert to one-hot
y_train_onehot = tf.keras.utils.to_categorical(y_train_aug, num_classes=2)
print(f"y_train_onehot shape: {y_train_onehot.shape}")

# Split train/validation (use original non-augmented data for validation)
y_val_onehot = tf.keras.utils.to_categorical(y_train, num_classes=2)
split_idx = int(0.8 * len(x_train))
x_val = x_train[split_idx:]
y_val = y_val_onehot[split_idx:]

print(f"\nSplit: {len(x_train_aug)} train (augmented), {len(x_val)} validation (original)")

# Build FOMO Model
print("\nBuilding FOMO model...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    alpha=0.35,
    include_top=False,
    weights='imagenet'
)

try:
    intermediate_layer = base_model.get_layer('block_6_expand_relu')
    print(f"Using intermediate layer: {intermediate_layer.name}")
    feature_extractor = models.Model(
        inputs=base_model.input,
        outputs=intermediate_layer.output
    )
except:
    print("Warning: block_6_expand_relu not found")
    feature_extractor = base_model

feature_extractor.trainable = True

model = models.Sequential([
    feature_extractor,
    layers.Conv2D(32, (1, 1), activation='relu', padding='same'),
    layers.Dropout(0.1),
    layers.Conv2D(2, (1, 1), activation='softmax', padding='same', name='output')
])

# Verify output shape
test_input = np.random.rand(1, 96, 96, 3).astype(np.float32)
test_output = model.predict(test_input, verbose=0)
print(f"Model output shape: {test_output.shape}")

if test_output.shape[1:3] != (12, 12):
    print(f"ERROR: Output is {test_output.shape}, expected (1, 12, 12, 2)")
    exit(1)

model.summary()

# Compile with Focal Loss
print("Using Focal Loss for severe class imbalance...")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=FocalLoss(alpha=0.9, gamma=3.0),
    metrics=['accuracy']
)

# Train
print("\nStarting training...")
history = model.fit(
    x_train_aug, y_train_onehot,
    validation_data=(x_val, y_val),
    epochs=200,
    batch_size=8,
    verbose=1,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=30,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )
    ]
)

# Evaluate
print("\nEvaluating...")
val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

# Test on one sample
print("\nTesting on one sample...")
sample_pred = model.predict(x_val[0:1], verbose=0)
print(f"Prediction shape: {sample_pred.shape}")
print(f"Fruit fly confidence range: [{sample_pred[0, :, :, 1].min():.4f}, {sample_pred[0, :, :, 1].max():.4f}]")
print(f"Detections above 0.5: {np.sum(sample_pred[0, :, :, 1] > 0.5)}")
print(f"Detections above 0.3: {np.sum(sample_pred[0, :, :, 1] > 0.3)}")

# Export with INT8 quantization
print("\nQuantizing model...")

def representative_dataset():
    for i in range(min(100, len(x_train_aug))):
        yield [x_train_aug[i:i+1]]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

output_file = 'fomo_fruitfly.tflite'
with open(output_file, 'wb') as f:
    f.write(tflite_model)

print(f"\n✅ Saved {output_file} ({len(tflite_model)} bytes)")

# Convert to C array
print("\nConverting to C array...")
with open('fomo_fruitfly_model_data.cc', 'w') as f:
    f.write('#include <cstdint>\n\n')
    f.write('#include "./fomo_fruitfly_model_data.h"\n\n')
    f.write('alignas(16) const unsigned char g_fomo_fruitfly_model_data[] = {')
    
    for i, byte in enumerate(tflite_model):
        if i % 12 == 0:
            f.write('\n  ')
        f.write(f'0x{byte:02x},')
    
    f.write('\n};\n\n')
    f.write(f'const int g_fomo_fruitfly_model_data_len = {len(tflite_model)};\n')

print("✅ Saved fomo_fruitfly_model_data.cc")
print("\n🎉 Training complete with augmentation!")
print("Next: Run test_fomo_model.py to verify performance")