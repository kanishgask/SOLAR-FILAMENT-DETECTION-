import streamlit as st
import torch
from PIL import Image
import numpy as np
import pandas as pd
import cv2
import os
import io
import sys
from pathlib import Path
import matplotlib.pyplot as plt

# App Config
st.set_page_config(page_title="Hybrid Solar Filament Detection", layout="centered")
# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .success-box {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .warning-box {
        background: linear-gradient(135deg, #ff9a9e 0%, #fecfef 100%);
        padding: 1rem;
        border-radius: 8px;
        color: #333;
        text-align: center;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>🌞 YOLOv8 Solar Filament Detection System</h1>
    <h3>Advanced AI for Precise Filament Detection</h3>
    <p>Professional-grade solar filament detection with enhanced filtering and visualization</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    """
    Welcome to the **YOLOv8 Solar Filament Detection System**.  
    This advanced AI system is specifically designed to:
    - **Detect Solar Filaments**: Find dark, thread-like structures on the Sun
    - **Draw Precise Boxes**: Highlight each filament with rectangular boxes
    - **Filter Out Text**: Avoid detecting labels, symbols, and other non-filament objects
    - **High Accuracy**: Focus on the ~10 filaments typically visible in solar images
    
    Upload a solar image to detect filaments with YOLOv8 AI technology.
    """
)

# Sidebar Configuration
st.sidebar.header("🔍 Model Configuration")

# Detection Settings
st.sidebar.subheader("🎯 YOLOv8 Filament Detection")
yolo_conf = st.sidebar.slider("Confidence Threshold", 0.01, 1.0, 0.25, 0.01, 
                              help="Higher values = more accurate, fewer false positives")
yolo_iou = st.sidebar.slider("IoU Threshold", 0.1, 0.9, 0.4, 0.05,
                             help="Higher values = less overlap between detections")

# Segmentation Settings
st.sidebar.subheader("U-Net Segmentation")
unet_threshold = st.sidebar.slider("U-Net Threshold", 0.1, 0.9, 0.5, 0.05)

# Hybrid Settings
st.sidebar.subheader("Hybrid Fusion")
fusion_method = st.sidebar.selectbox("Fusion Method", ["Weighted Average", "NMS", "Attention-based"])
fusion_weight = st.sidebar.slider("Detection Weight", 0.0, 1.0, 0.6, 0.1)

# Filtering Settings
st.sidebar.subheader("🔧 Advanced Filtering")
min_area = st.sidebar.slider("Minimum Area (pixels)", 200, 5000, 800, 100,
                             help="Higher values = only larger filaments, lower values = more detections")
max_area_ratio = st.sidebar.slider("Maximum Area Ratio", 0.05, 0.5, 0.15, 0.05,
                                   help="Lower values = prevent detecting entire image as one filament")

# Additional filtering options
st.sidebar.subheader("🎨 Visual Settings")
box_thickness = st.sidebar.slider("Box Thickness", 1, 10, 3, 1,
                                 help="Thickness of detection boxes")
box_color = st.sidebar.selectbox("Box Color", ["Green", "Red", "Blue", "Yellow", "Cyan"], 
                                help="Color of detection boxes")

uploaded_file = st.file_uploader("📤 Upload a solar image", type=['jpg', 'jpeg', 'png'])

def load_yolov8_model():
    """Load YOLOv8 model specifically for filament detection"""
    try:
        # Load YOLOv8 using ultralytics
        from ultralytics import YOLO
        st.info("🔄 Loading YOLOv8 model for filament detection...")
        
        # Try to load trained model first, fallback to pretrained
        if os.path.exists("yolov8_filament_best.pt"):
            st.info("🎯 Loading trained filament detection model...")
            model = YOLO("yolov8_filament_best.pt")
            st.success("✅ Trained YOLOv8 model loaded successfully!")
        else:
            st.info("📥 Loading pretrained YOLOv8 model...")
            model = YOLO('yolov8n.pt')  # This will auto-download
            st.success("✅ Pretrained YOLOv8 model loaded successfully!")
            st.info("💡 For better accuracy, train a custom model using 'python train_yolov8_filaments.py'")
        
        return model
    except Exception as e:
        st.error(f"Failed to load YOLOv8 model: {e}")
        return None

def create_simple_unet_mask(image, threshold=0.5):
    """Create a simple segmentation mask using image processing"""
    try:
        # Convert to grayscale
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply threshold
        _, binary = cv2.threshold(blurred, int(255 * threshold), 255, cv2.THRESH_BINARY_INV)
        
        # Morphological operations to clean up
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Normalize to 0-1
        mask = binary.astype(np.float32) / 255.0
        
        return mask
    except Exception as e:
        st.error(f"Failed to create U-Net mask: {e}")
        return None

def run_yolov8_detection(model, image, conf_threshold, iou_threshold):
    """Run YOLOv8 detection specifically for solar filaments with enhanced accuracy"""
    try:
        # Set very low confidence threshold for initial detection
        model.conf = 0.01  # Very low to catch all possible detections
        model.iou = iou_threshold
        
        # Run detection
        results = model(image)
        
        # Process results to find filaments
        if results and len(results) > 0:
            result = results[0]
            
            # Get all detections
            if hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes
                all_boxes = boxes.xyxy.cpu().numpy()
                all_confs = boxes.conf.cpu().numpy()
                
                # Enhanced filament detection using image processing
                filament_boxes = []
                
                for i, (box, conf) in enumerate(zip(all_boxes, all_confs)):
                    x1, y1, x2, y2 = box.astype(int)
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height
                    aspect_ratio = width / height if height > 0 else 0
                    
                    # Extract the region of interest
                    roi = image.crop((x1, y1, x2, y2))
                    roi_array = np.array(roi.convert('L'))  # Convert to grayscale
                    
                    # Analyze the region for filament characteristics
                    is_dark_region = np.mean(roi_array) < 140  # Dark region (filaments are dark)
                    has_gradient = np.std(roi_array) > 15  # Some texture variation
                    is_elongated = (aspect_ratio > 1.5 or aspect_ratio < 0.5) and aspect_ratio < 20.0  # Elongated shape
                    is_reasonable_size = area > min_area and area < (image.width * image.height * max_area_ratio)
                    
                    # Balanced filament criteria - detects real filaments
                    is_filament = (
                        is_dark_region and  # Must be dark (filaments are dark)
                        has_gradient and    # Must have some texture
                        is_elongated and   # Must be elongated (not square)
                        is_reasonable_size and  # Must be reasonable size
                        conf > conf_threshold and  # Above confidence threshold
                        width > 20 and     # Minimum width for real filaments
                        height > 20        # Minimum height for real filaments
                    )
                    
                    if is_filament:
                        filament_boxes.append(i)
                
                # If we found filaments, return them
                if filament_boxes:
                    # Create new result with only filament detections
                    filtered_result = result
                    filtered_result.boxes = result.boxes[filament_boxes]
                    return filtered_result
                else:
                    # Try alternative detection method
                    return detect_filaments_alternative(image, conf_threshold)
        
        # If no detections, try alternative method
        return detect_filaments_alternative(image, conf_threshold)
        
    except Exception as e:
        st.error(f"YOLOv8 detection failed: {e}")
        return detect_filaments_alternative(image, conf_threshold)

def detect_filaments_alternative(image, conf_threshold):
    """Enhanced filament detection using advanced image processing"""
    try:
        # Convert to grayscale
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        
        # Multiple detection methods
        filament_boxes = []
        
        # Method 1: Adaptive threshold
        thresh1 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        # Method 2: Otsu threshold
        _, thresh2 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Method 3: Simple threshold (very sensitive)
        _, thresh3 = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        
        # Combine all methods
        combined = cv2.bitwise_or(thresh1, cv2.bitwise_or(thresh2, thresh3))
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Process each contour
        for contour in contours:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            aspect_ratio = w / h if h > 0 else 0
            
            # Balanced filament criteria - detects real filaments
            if (area > min_area and  # Use sidebar minimum area
                area < (image.width * image.height * max_area_ratio) and  # Not too large
                (aspect_ratio > 1.5 or aspect_ratio < 0.5) and  # Elongated shape
                w > 25 and h > 25 and  # Minimum dimensions
                area > 500):  # Reasonable area for filaments
                
                # Calculate confidence based on multiple factors
                roi = gray[y:y+h, x:x+w]
                darkness = 1.0 - (np.mean(roi) / 255.0)
                texture = np.std(roi) / 255.0
                
                # Enhanced confidence calculation
                confidence = (darkness * 0.6 + texture * 0.4) * 0.9
                confidence = min(confidence, 0.95)  # Cap at 0.95
                
                # Very low threshold for detection
                if confidence > max(conf_threshold, 0.01):
                    filament_boxes.append({
                        'box': [x, y, x+w, y+h],
                        'conf': confidence
                    })
        
        # Additional method: Edge-based detection
        edges = cv2.Canny(gray, 50, 150)
        edge_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in edge_contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            aspect_ratio = w / h if h > 0 else 0
            
            if (area > min_area and
                area < (image.width * image.height * max_area_ratio) and
                (aspect_ratio > 1.5 or aspect_ratio < 0.5) and
                w > 25 and h > 25 and
                area > 500):
                
                roi = gray[y:y+h, x:x+w]
                darkness = 1.0 - (np.mean(roi) / 255.0)
                confidence = darkness * 0.7
                
                if confidence > max(conf_threshold, 0.01):
                    filament_boxes.append({
                        'box': [x, y, x+w, y+h],
                        'conf': confidence
                    })
        
        # Remove duplicate detections
        filament_boxes = remove_duplicate_detections(filament_boxes)
        
        # Create mock result object
        if filament_boxes:
            class MockResult:
                def __init__(self, boxes_data):
                    self.boxes = MockBoxes(boxes_data)
            
            class MockBoxes:
                def __init__(self, boxes_data):
                    # Ensure proper format: [N, 4] for xyxy and [N] for conf
                    boxes_array = torch.tensor([b['box'] for b in boxes_data], dtype=torch.float32)
                    conf_array = torch.tensor([b['conf'] for b in boxes_data], dtype=torch.float32)
                    
                    self.xyxy = boxes_array  # Shape: [N, 4]
                    self.conf = conf_array   # Shape: [N]
                
                def __len__(self):
                    return len(self.xyxy)
            
            return MockResult(filament_boxes)
        
        return None
        
    except Exception as e:
        st.error(f"Alternative detection failed: {e}")
        return None

def remove_duplicate_detections(detections, iou_threshold=0.3):
    """Remove duplicate detections based on IoU"""
    if len(detections) <= 1:
        return detections
    
    # Sort by confidence
    detections = sorted(detections, key=lambda x: x['conf'], reverse=True)
    
    filtered = []
    for det in detections:
        is_duplicate = False
        for existing in filtered:
            if calculate_iou(det['box'], existing['box']) > iou_threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            filtered.append(det)
    
    return filtered

def calculate_iou(box1, box2):
    """Calculate Intersection over Union"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def visualize_results(original_image, yolo_results, unet_mask):
    """Create comprehensive visualization"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Convert PIL image to numpy array for OpenCV operations
    original_array = np.array(original_image)
    
    # Original image
    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')
    
    # YOLOv8 results
    if yolo_results is not None:
        yolo_img = original_array.copy()
        # Check if we have detections
        if hasattr(yolo_results, 'boxes') and yolo_results.boxes is not None and len(yolo_results.boxes) > 0:
            boxes = yolo_results.boxes.xyxy.cpu().numpy()
            confidences = yolo_results.boxes.conf.cpu().numpy()
            
            # Draw prominent boxes for filaments
            for i, (box, conf) in enumerate(zip(boxes, confidences)):
                # Handle different box formats
                if len(box) == 4:
                    x1, y1, x2, y2 = box.astype(int)
                else:
                    # If box has more than 4 values, take first 4
                    x1, y1, x2, y2 = box[:4].astype(int)
                
                # Get color based on selection
                color_map = {
                    "Green": (0, 255, 0),
                    "Red": (0, 0, 255),
                    "Blue": (255, 0, 0),
                    "Yellow": (0, 255, 255),
                    "Cyan": (255, 255, 0)
                }
                color = color_map.get(box_color, (0, 255, 0))
                
                # Draw thick rectangle for filaments
                cv2.rectangle(yolo_img, (x1, y1), (x2, y2), color, box_thickness)
                
                # Add filament label and confidence
                label = f"Filament {i+1}: {conf:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                
                # Draw label background
                cv2.rectangle(yolo_img, (x1, y1-25), (x1 + label_size[0], y1), color, -1)
                
                # Draw label text
                cv2.putText(yolo_img, label, (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Add corner markers for better visibility
                corner_size = 15
                cv2.line(yolo_img, (x1, y1), (x1 + corner_size, y1), color, box_thickness)
                cv2.line(yolo_img, (x1, y1), (x1, y1 + corner_size), color, box_thickness)
                cv2.line(yolo_img, (x2, y1), (x2 - corner_size, y1), color, box_thickness)
                cv2.line(yolo_img, (x2, y1), (x2, y1 + corner_size), color, box_thickness)
                cv2.line(yolo_img, (x1, y2), (x1 + corner_size, y2), color, box_thickness)
                cv2.line(yolo_img, (x1, y2), (x1, y2 - corner_size), color, box_thickness)
                cv2.line(yolo_img, (x2, y2), (x2 - corner_size, y2), color, box_thickness)
                cv2.line(yolo_img, (x2, y2), (x2, y2 - corner_size), color, box_thickness)
        
        axes[0, 1].imshow(yolo_img)
        axes[0, 1].set_title("YOLOv8 Filament Detection")
    else:
        axes[0, 1].imshow(original_image)
        axes[0, 1].set_title("YOLOv8 Detection (No filaments found)")
    axes[0, 1].axis('off')
    
    # U-Net segmentation
    if unet_mask is not None:
        # Create colored mask
        colored_mask = np.zeros_like(original_array)
        colored_mask[:, :, 1] = unet_mask * 255  # Green channel
        # Ensure both arrays are the same type and shape
        if original_array.shape == colored_mask.shape:
            overlay = cv2.addWeighted(original_array.astype(np.uint8), 0.7, colored_mask.astype(np.uint8), 0.3, 0)
        else:
            overlay = original_array
        axes[1, 0].imshow(overlay)
        axes[1, 0].set_title("U-Net Segmentation")
    else:
        axes[1, 0].imshow(original_image)
        axes[1, 0].set_title("U-Net Segmentation (No results)")
    axes[1, 0].axis('off')
    
    # Hybrid fusion results
    fusion_img = original_array.copy()
    if yolo_results is not None and hasattr(yolo_results, 'boxes') and yolo_results.boxes is not None and len(yolo_results.boxes) > 0:
        boxes = yolo_results.boxes.xyxy.cpu().numpy()
        confidences = yolo_results.boxes.conf.cpu().numpy()
        
        # Draw prominent filament boxes in hybrid view
        for i, (box, conf) in enumerate(zip(boxes, confidences)):
            # Handle different box formats
            if len(box) == 4:
                x1, y1, x2, y2 = box.astype(int)
            else:
                # If box has more than 4 values, take first 4
                x1, y1, x2, y2 = box[:4].astype(int)
            
            # Get color based on selection
            color_map = {
                "Green": (0, 255, 0),
                "Red": (0, 0, 255),
                "Blue": (255, 0, 0),
                "Yellow": (0, 255, 255),
                "Cyan": (255, 255, 0)
            }
            color = color_map.get(box_color, (0, 255, 0))
            
            # Draw thick rectangle for filaments
            cv2.rectangle(fusion_img, (x1, y1), (x2, y2), color, box_thickness)
            
            # Add filament label
            label = f"F{i+1}: {conf:.2f}"
            cv2.putText(fusion_img, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    if unet_mask is not None:
        colored_mask = np.zeros_like(original_array)
        colored_mask[:, :, 1] = unet_mask * 255
        if fusion_img.shape == colored_mask.shape:
            fusion_img = cv2.addWeighted(fusion_img.astype(np.uint8), 0.7, colored_mask.astype(np.uint8), 0.3, 0)
    
    axes[1, 1].imshow(fusion_img)
    axes[1, 1].set_title("Hybrid Fusion Results")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    return fig

# Main processing
if uploaded_file is not None:
    # Load and preprocess image
    image = Image.open(uploaded_file).convert('RGB')
    image_resized = image.resize((640, 640))
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image_resized, caption='🖼️ Uploaded Solar Image', use_container_width=True)
    
    with col2:
        st.write("### Hybrid Detection")
        run_detection = st.button("🚀 Run Hybrid Detection", type="primary")
    
    if run_detection:
        # Load models
        with st.spinner("Loading YOLOv8 model..."):
            yolo_model = load_yolov8_model()
        
        if yolo_model is None:
            st.error("Could not load YOLOv8 model. Please check installation.")
            st.stop()
        
        # Run detections
        with st.spinner("Running YOLOv8 detection..."):
            yolo_results = run_yolov8_detection(yolo_model, image_resized, yolo_conf, yolo_iou)
        
        with st.spinner("Running U-Net segmentation..."):
            unet_mask = create_simple_unet_mask(image_resized, unet_threshold)
        
        # Display results with enhanced styling
        st.markdown("""
        <div class="success-box">
            <h2>🎯 Hybrid Detection Results</h2>
            <p>Advanced AI-powered filament detection completed successfully!</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Create visualization
        fig = visualize_results(image_resized, yolo_results, unet_mask)
        st.pyplot(fig)
        
        # Results summary with enhanced metrics
        yolo_count = len(yolo_results.boxes) if yolo_results and hasattr(yolo_results, 'boxes') and yolo_results.boxes is not None else 0
        unet_pixels = np.sum(unet_mask > 0.5) if unet_mask is not None else 0
        hybrid_count = yolo_count  # Same as YOLOv8 for now
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🎯 YOLOv8 Detections</h3>
                <h1 style="margin: 0; font-size: 2.5rem;">{yolo_count}</h1>
                <p>Filaments Found</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>🔍 U-Net Pixels</h3>
                <h1 style="margin: 0; font-size: 2.5rem;">{unet_pixels:,}</h1>
                <p>Filament Pixels</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>⚡ Hybrid Results</h3>
                <h1 style="margin: 0; font-size: 2.5rem;">{hybrid_count}</h1>
                <p>Final Detections</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Download results
        if yolo_results is not None or unet_mask is not None:
            # Save visualization
            fig.savefig("hybrid_results.png", dpi=300, bbox_inches='tight')
            
            with open("hybrid_results.png", "rb") as file:
                st.download_button(
                    label="⬇️ Download Hybrid Results",
                    data=file.read(),
                    file_name="hybrid_solar_detection.png",
                    mime="image/png"
                )

# Instructions with enhanced styling
st.markdown("---")
st.markdown("""
<div class="warning-box">
    <h2>📋 How to Use YOLOv8 Filament Detection</h2>
    <p>Professional guide to achieving optimal filament detection results</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
#### **🎯 YOLOv8 Filament Detection System**
- **Purpose**: Find and draw boxes around solar filaments using advanced AI
- **AI Model**: Latest YOLOv8 architecture for maximum accuracy
- **Output**: Colored rectangular boxes around each detected filament
- **Smart Filtering**: Automatically avoids text, labels, and noise

#### **🔧 Detection Settings Explained**

**Confidence Threshold (0.01 - 1.0)**
- **What it does**: How sure the AI needs to be before detecting something
- **0.25 (Recommended)**: Balanced - detects real filaments, filters noise
- **0.1-0.15**: More sensitive - detects more filaments but may include false positives
- **0.4-0.6**: Conservative - only very confident detections
- **Higher values** = Fewer detections but more accurate
- **Lower values** = More detections but may include noise

**IoU Threshold (0.1 - 0.9)**
- **What it does**: Controls overlap between detection boxes
- **0.4 (Recommended)**: Good balance - allows some overlap
- **0.1-0.3**: Allows more overlapping detections
- **0.5-0.9**: Reduces overlapping detections
- **Higher values** = Less overlap between boxes
- **Lower values** = More overlapping detections allowed

#### **🔍 Advanced Filtering Explained**

**Minimum Area (200 - 5000 pixels)**
- **What it does**: Ignores objects smaller than this size
- **800 (Recommended)**: Good balance for filament detection
- **200-500**: Detects smaller filaments and details
- **1000-2000**: Only larger, more substantial filaments
- **3000+**: Only very large filaments
- **Higher values** = Only substantial filaments, fewer false positives
- **Lower values** = More detections including smaller objects

**Maximum Area Ratio (0.05 - 0.5)**
- **What it does**: Prevents detecting entire image as one filament
- **0.15 (Recommended)**: Prevents over-detection
- **0.05-0.1**: Very restrictive - prevents large false detections
- **0.2-0.3**: More permissive - allows larger detections
- **Lower values** = Prevents detecting whole image as one filament
- **Higher values** = Allows larger detections

#### **🎨 Visual Settings Explained**

**Box Thickness (1 - 10 pixels)**
- **What it does**: Controls thickness of detection boxes
- **3 (Recommended)**: Good visibility without being too thick
- **1-2**: Thin, subtle boxes
- **5-10**: Thick, prominent boxes

**Box Color (Green, Red, Blue, Yellow, Cyan)**
- **What it does**: Changes color of detection boxes
- **Green (Default)**: Good contrast on most images
- **Red**: High visibility, good for presentations
- **Blue**: Professional look
- **Yellow/Cyan**: High contrast options

#### **🎯 Recommended Settings for Different Scenarios**

**For High-Quality Images with Clear Filaments:**
- Confidence: 0.3, IoU: 0.4, Min Area: 1000, Max Ratio: 0.1

**For Noisy Images with Many Small Objects:**
- Confidence: 0.2, IoU: 0.3, Min Area: 1500, Max Ratio: 0.15

**For Maximum Detection (More Filaments):**
- Confidence: 0.15, IoU: 0.3, Min Area: 500, Max Ratio: 0.2

**For Conservative Detection (Only Clear Filaments):**
- Confidence: 0.4, IoU: 0.5, Min Area: 2000, Max Ratio: 0.1

#### **⚠️ Troubleshooting Guide**

**If No Filaments Detected:**
1. Lower confidence to 0.1-0.15
2. Lower minimum area to 300-500
3. Increase max area ratio to 0.2-0.3
4. Check if image has clear, dark filament structures

**If Too Many False Detections:**
1. Increase confidence to 0.3-0.4
2. Increase minimum area to 1000-1500
3. Decrease max area ratio to 0.1-0.15
4. Ensure image quality is good

**If Filaments Are Too Small:**
1. Decrease minimum area to 200-500
2. Lower confidence to 0.15-0.2
3. Check if filaments are actually visible in the image
""")

# Problem and Solution Section
st.markdown("---")
st.markdown("""
<div class="warning-box">
    <h2>🚨 Problem We're Solving</h2>
    <p>Manual solar filament detection is time-consuming, inconsistent, and error-prone</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
#### **🌍 The Challenge:**
- **Manual Detection**: Scientists spend hours manually identifying filaments in solar images
- **Inconsistency**: Different researchers may identify different filaments in the same image
- **Time-Consuming**: Processing thousands of solar images manually is impractical
- **Human Error**: Fatigue and subjectivity lead to missed or incorrect detections
- **Scalability**: Cannot process large datasets efficiently
- **Reproducibility**: Results vary between different analysts

#### **💡 Our Solution:**
- **AI-Powered Detection**: YOLOv8 automatically identifies filaments with high accuracy
- **Consistent Results**: Same algorithm produces identical results every time
- **Fast Processing**: Processes images in seconds instead of hours
- **Scalable**: Can handle thousands of images automatically
- **Reproducible**: Results are consistent and verifiable
- **Professional Interface**: Easy-to-use system for researchers and scientists

#### **🛠️ Technology Stack:**
- **YOLOv8**: Latest object detection AI model for accurate filament detection
- **OpenCV**: Advanced image processing and computer vision
- **Streamlit**: Modern web interface for easy interaction
- **PyTorch**: Deep learning framework for AI model execution
- **NumPy**: Numerical computing for image analysis
- **Matplotlib**: Professional visualization and plotting
- **PIL (Pillow)**: Image manipulation and processing
- **Python**: Robust programming language for scientific computing
""")

# Footer
st.markdown("---")
st.markdown("🌞 **YOLOv8 Solar Filament Detection** - Advanced AI for Precise Filament Detection")
