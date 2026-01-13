"""
Test FOMO model before deploying to MCU
This script verifies:
1. Model loads correctly
2. Input/output shapes match expectations
3. Quantization parameters
4. Sample inference works
"""

import numpy as np
import tensorflow as tf
import cv2
from pathlib import Path
import json

# Paths
MODEL_PATH = "fomo_fruitfly.tflite"
TEST_DIR = Path("mff/test")
LABELS_FILE = Path("mff/test_labels.json")

def analyze_tflite_model(model_path):
    """Analyze TFLite model structure and quantization"""
    print("="*60)
    print("ANALYZING TFLITE MODEL")
    print("="*60)
    
    # Load the model
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    
    print("\n📥 INPUT TENSOR:")
    print(f"  Name: {input_details['name']}")
    print(f"  Shape: {input_details['shape']}")
    print(f"  Type: {input_details['dtype']}")
    
    if input_details['dtype'] == np.int8:
        quant_params = input_details['quantization_parameters']
        print(f"  Quantization:")
        print(f"    Scale: {quant_params['scales'][0]}")
        print(f"    Zero Point: {quant_params['zero_points'][0]}")
    
    print("\n📤 OUTPUT TENSOR:")
    print(f"  Name: {output_details['name']}")
    print(f"  Shape: {output_details['shape']}")
    print(f"  Type: {output_details['dtype']}")
    
    if output_details['dtype'] == np.int8:
        quant_params = output_details['quantization_parameters']
        print(f"  Quantization:")
        print(f"    Scale: {quant_params['scales'][0]}")
        print(f"    Zero Point: {quant_params['zero_points'][0]}")
    
    # Expected shapes for FOMO
    expected_input = [1, 96, 96, 3]  # or [1, 96, 96, 1] for grayscale
    expected_output = [1, 12, 12, 2]  # Grid of 12x12, 2 classes
    
    print("\n✅ VALIDATION:")
    input_ok = list(input_details['shape']) == expected_input or list(input_details['shape']) == [1, 96, 96, 1]
    output_ok = list(output_details['shape']) == expected_output
    
    print(f"  Input shape matches: {input_ok}")
    if not input_ok:
        print(f"    Expected: {expected_input} or [1, 96, 96, 1]")
        print(f"    Got: {list(input_details['shape'])}")
    
    print(f"  Output shape matches: {output_ok}")
    if not output_ok:
        print(f"    Expected: {expected_output}")
        print(f"    Got: {list(output_details['shape'])}")
    
    print(f"  Input is INT8: {input_details['dtype'] == np.int8}")
    print(f"  Output is INT8: {output_details['dtype'] == np.int8}")
    
    return interpreter, input_details, output_details

def preprocess_image(img_path, input_details):
    """Preprocess image to match model input"""
    # Read image
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Cannot read: {img_path}")
    
    print(f"\n  Original size: {img.shape}")
    
    # Get expected input shape
    _, height, width, channels = input_details['shape']
    
    # Convert color space if needed
    if channels == 1 and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = np.expand_dims(img, axis=-1)
    elif channels == 3 and len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # Resize
    if len(img.shape) == 2:
        img = cv2.resize(img, (width, height))
        img = np.expand_dims(img, axis=-1)
    else:
        img = cv2.resize(img, (width, height))
    
    print(f"  Resized to: {img.shape}")
    
    # Normalize to [0, 1]
    img_float = img.astype(np.float32) / 255.0
    
    # Quantize if model expects int8
    if input_details['dtype'] == np.int8:
        quant_params = input_details['quantization_parameters']
        scale = quant_params['scales'][0]
        zero_point = quant_params['zero_points'][0]
        
        # Quantize: q = float / scale + zero_point
        img_quantized = (img_float / scale + zero_point).astype(np.int8)
        print(f"  Quantized: scale={scale:.6f}, zero_point={zero_point}")
        print(f"  Value range: [{img_quantized.min()}, {img_quantized.max()}]")
        
        # Add batch dimension
        return np.expand_dims(img_quantized, axis=0)
    else:
        # Add batch dimension
        return np.expand_dims(img_float, axis=0)

def run_inference(interpreter, input_details, output_details, input_data):
    """Run inference and return results"""
    # Set input
    interpreter.set_tensor(input_details['index'], input_data)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    output_data = interpreter.get_tensor(output_details['index'])
    
    return output_data

def parse_fomo_output(output_data, output_details, threshold=0.5):
    """Parse FOMO output grid to find detections"""
    # Dequantize if needed
    if output_details['dtype'] == np.int8:
        quant_params = output_details['quantization_parameters']
        scale = quant_params['scales'][0]
        zero_point = quant_params['zero_points'][0]
        output_float = (output_data.astype(np.float32) - zero_point) * scale
    else:
        output_float = output_data
    
    # Remove batch dimension
    output_grid = output_float[0]  # Shape: (12, 12, 2)
    
    detections = []
    grid_h, grid_w, num_classes = output_grid.shape
    
    print(f"\n  Output grid shape: {output_grid.shape}")
    
    # DEBUG: Show confidence statistics
    class_0_conf = output_grid[:, :, 0]  # Background
    class_1_conf = output_grid[:, :, 1]  # Fruit fly
    
    print(f"\n  📊 Confidence Statistics:")
    print(f"    Background (class 0):")
    print(f"      min={class_0_conf.min():.4f}, max={class_0_conf.max():.4f}, mean={class_0_conf.mean():.4f}")
    print(f"    Fruit Fly (class 1):")
    print(f"      min={class_1_conf.min():.4f}, max={class_1_conf.max():.4f}, mean={class_1_conf.mean():.4f}")
    
    # Find top 5 highest confidence cells for fruit fly
    flat_indices = np.argsort(class_1_conf.flatten())[::-1][:5]
    print(f"\n  🔝 Top 5 confidence scores for fruit fly:")
    for i, flat_idx in enumerate(flat_indices):
        y = flat_idx // grid_w
        x = flat_idx % grid_w
        conf = class_1_conf[y, x]
        print(f"    [{i+1}] Grid({x}, {y}): {conf:.4f}")
    
    print(f"\n  Searching for detections (threshold={threshold})...")
    
    # Class 1 is fruit fly (class 0 is background)
    for y in range(grid_h):
        for x in range(grid_w):
            # Get confidence for fruit fly class
            confidence = output_grid[y, x, 1]
            
            if confidence > threshold:
                # Convert grid position to pixel position
                # Grid cell size = 96 / 12 = 8 pixels
                pixel_x = x * 8 + 4  # Center of cell
                pixel_y = y * 8 + 4
                
                detections.append({
                    'grid_x': x,
                    'grid_y': y,
                    'pixel_x': pixel_x,
                    'pixel_y': pixel_y,
                    'confidence': float(confidence)
                })
    
    return detections

def visualize_detections(img_path, detections, input_details):
    """Visualize detections on image"""
    img = cv2.imread(str(img_path))
    _, height, width, channels = input_details['shape']
    
    # Resize to model input size for visualization
    img_resized = cv2.resize(img, (width, height))
    
    # Draw detections
    for det in detections:
        x, y = det['pixel_x'], det['pixel_y']
        conf = det['confidence']
        
        # Draw circle at detection point
        cv2.circle(img_resized, (x, y), 4, (0, 255, 0), -1)
        
        # Draw text
        text = f"{conf:.2f}"
        cv2.putText(img_resized, text, (x + 5, y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    return img_resized

def test_model():
    """Main test function"""
    # 1. Analyze model
    interpreter, input_details, output_details = analyze_tflite_model(MODEL_PATH)
    
    # 2. Load test images
    print("\n" + "="*60)
    print("TESTING INFERENCE")
    print("="*60)
    
    with open(LABELS_FILE, 'r') as f:
        labels_data = json.load(f)
    
    # Get first 3 test images
    test_images = []
    for file_info in labels_data['files'][:3]:
        if file_info['category'] == 'testing':
            img_path = TEST_DIR / file_info['path']
            if img_path.exists():
                test_images.append({
                    'path': img_path,
                    'name': file_info['path'],
                    'gt_boxes': file_info.get('boundingBoxes', [])
                })
    
    # 3. Test each image
    for i, sample in enumerate(test_images):
        print(f"\n--- Test {i+1}: {sample['name']} ---")
        print(f"  Ground truth: {len(sample['gt_boxes'])} fruit flies")
        
        # Preprocess
        input_data = preprocess_image(sample['path'], input_details)
        
        # Run inference
        output_data = run_inference(interpreter, input_details, output_details, input_data)
        
        # Parse detections
        detections = parse_fomo_output(output_data, output_details, threshold=0.5)
        
        print(f"\n  🎯 Found {len(detections)} detections:")
        for j, det in enumerate(detections):
            print(f"    [{j}] Grid({det['grid_x']}, {det['grid_y']}) -> "
                  f"Pixel({det['pixel_x']}, {det['pixel_y']}) conf={det['confidence']:.3f}")
        
        # Visualize (optional - save to file)
        vis_img = visualize_detections(sample['path'], detections, input_details)
        output_path = f"detection_result_{i+1}.jpg"
        cv2.imwrite(output_path, vis_img)
        print(f"\n  💾 Saved visualization to: {output_path}")
    
    # 4. Summary
    print("\n" + "="*60)
    print("SUMMARY FOR C++ CODE")
    print("="*60)
    print("\nUpdate these values in your C++ code:")
    print(f"  #define IMG_W {input_details['shape'][2]}")
    print(f"  #define IMG_H {input_details['shape'][1]}")
    print(f"  #define IMG_C {input_details['shape'][3]}")
    print(f"  #define GRID_W {output_details['shape'][2]}")
    print(f"  #define GRID_H {output_details['shape'][1]}")
    
    if input_details['dtype'] == np.int8:
        in_quant = input_details['quantization_parameters']
        print(f"\n  Input quantization:")
        print(f"    scale = {in_quant['scales'][0]}")
        print(f"    zero_point = {in_quant['zero_points'][0]}")
    
    if output_details['dtype'] == np.int8:
        out_quant = output_details['quantization_parameters']
        print(f"\n  Output quantization:")
        print(f"    scale = {out_quant['scales'][0]}")
        print(f"    zero_point = {out_quant['zero_points'][0]}")

if __name__ == "__main__":
    try:
        test_model()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you have:")
        print("  - fomo_fruitfly.tflite")
        print("  - mff/test/ directory with images")
        print("  - mff/test_labels.json")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()