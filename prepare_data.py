import json
import cv2
import numpy as np
import os
from tqdm import tqdm # You might need to run: pip install tqdm opencv-python

# --- CONFIGURATION ---
JSON_FILE = 'mff/train_labels.json'
IMAGE_DIR = 'mff/train'       # Folder name where your images are
IMG_WIDTH = 96            # STM32 Input Width
IMG_HEIGHT = 96           # STM32 Input Height
GRID_SIZE = 8             # FOMO usually divides by 8 (96/8 = 12x12 grid)
OUTPUT_GRID_W = IMG_WIDTH // GRID_SIZE
OUTPUT_GRID_H = IMG_HEIGHT // GRID_SIZE

def process_dataset():
    # 1. Load the JSON
    print(f"Loading {JSON_FILE}...")
    with open(JSON_FILE, 'r') as f:
        data = json.load(f)

    # Prepare lists to hold data
    x_data = [] # Images
    y_data = [] # Labels (Grids)

    files_list = data['files']
    print(f"Found {len(files_list)} entries. Starting processing...")

    for item in tqdm(files_list):
        filename = item['path']
        full_path = os.path.join(IMAGE_DIR, filename)

        # Safety check: does image exist?
        if not os.path.exists(full_path):
            print(f"Warning: {filename} not found.")
            continue

        # 2. Read and Preprocess Image
        # Read as Color (STM32 supports RGB565, we train in RGB)
        img = cv2.imread(full_path)
        if img is None: continue

        orig_h, orig_w, _ = img.shape

        # Resize to 96x96
        img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        
        # Normalize to 0.0 - 1.0 (float32)
        # This is standard for MobileNet input
        img_norm = img_resized.astype(np.float32) / 255.0
        x_data.append(img_norm)

        # 3. Create the FOMO Label Grid
        # Create a 12x12 grid. 
        # Background = 0, FruitFly = 1.
        # Shape: (12, 12, 2) -> One-Hot encoded is usually preferred by Keras
        # But let's create a (12, 12) map first.
        label_grid = np.zeros((OUTPUT_GRID_H, OUTPUT_GRID_W), dtype=np.int32)

        # Calculate Scale Factors (Original -> 96x96)
        scale_x = IMG_WIDTH / orig_w
        scale_y = IMG_HEIGHT / orig_h

        # Process Bounding Boxes
        for box in item.get('boundingBoxes', []):
            if box['label'] != 'fruitfly':
                continue

            # Calculate Center of Box in Original Image
            center_x = box['x'] + (box['width'] / 2)
            center_y = box['y'] + (box['height'] / 2)

            # Scale Center to New Image Size (96x96)
            new_cx = center_x * scale_x
            new_cy = center_y * scale_y

            # Determine Grid Cell (0 to 11)
            grid_x = int(new_cx / GRID_SIZE)
            grid_y = int(new_cy / GRID_SIZE)

            # Safety clamp (prevent crashing if box is on the very edge)
            grid_x = min(max(grid_x, 0), OUTPUT_GRID_W - 1)
            grid_y = min(max(grid_y, 0), OUTPUT_GRID_H - 1)

            # Set this cell to "1" (Fruit Fly class)
            label_grid[grid_y, grid_x] = 1

        y_data.append(label_grid)

    # 4. Convert to Numpy Arrays and Save
    X = np.array(x_data)
    Y = np.array(y_data)

    # Expand dims of Y to match Keras requirements if needed later 
    # (Usually (Batch, Height, Width, Classes))
    # For now, let's save the raw map.
    
    print(f"Saving shapes: X={X.shape}, Y={Y.shape}")
    np.save('x_train.npy', X)
    np.save('y_train.npy', Y)
    print("Success! Data prepared.")

if __name__ == "__main__":
    process_dataset()