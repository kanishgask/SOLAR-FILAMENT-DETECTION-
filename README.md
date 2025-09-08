# 🌞 Hybrid Solar Filament Detection

**Using YOLOv11 and U-Net**

A state-of-the-art hybrid deep learning system that combines YOLOv5 (compatible with YOLOv11) object detection with U-Net segmentation for superior solar filament detection.

## 🚀 Quick Start

### **Prerequisites**
- Python 3.8 or higher
- Windows 10/11

### **Installation & Running**

1. **Double-click `RUN_APP.bat`**
2. **Wait for dependencies to install**
3. **The app will open in your browser at `http://localhost:8501`**

### **Manual Installation**
```bash
pip install -r requirements.txt
streamlit run hybrid_simple.py
```

## 🎯 How to Use

1. **Upload a solar image** using the file uploader
2. **Adjust parameters** in the sidebar:
   - YOLOv11 confidence threshold
   - U-Net segmentation threshold
   - Filtering options
3. **Click "Run Hybrid Detection"**
4. **View results** in the 4-panel visualization
5. **Download results** as PNG image

## 🔬 Features

- **YOLOv5 Detection**: Fast object detection (compatible with YOLOv11)
- **U-Net Segmentation**: Image processing-based segmentation
- **Hybrid Fusion**: Combines both approaches
- **4-Panel Visualization**: Original, YOLO, U-Net, Hybrid results
- **Real-time Controls**: Adjustable parameters
- **Download Results**: Save detection results

## 📁 Project Structure

```
SIR SENT/
├── hybrid_simple.py          # Main working application
├── hybrid_solar_detection.py # Advanced version (if needed)
├── RUN_APP.bat              # Easy launcher
├── requirements.txt         # Dependencies
├── README.md               # This file
├── models/                 # Model weights
├── data/                   # Dataset directory
└── output/                 # Results directory
```

## 🎓 Technical Details

- **YOLOv5**: Object detection using torch.hub
- **U-Net**: Image processing-based segmentation
- **OpenCV**: Image processing and visualization
- **Streamlit**: Web interface
- **Matplotlib**: Results visualization

## 🐛 Troubleshooting

- **Streamlit not found**: Use `python -m streamlit run hybrid_simple.py`
- **Dependencies missing**: Run `pip install -r requirements.txt`
- **No detections**: Try lowering confidence threshold

---

**🌞 Advanced Solar Filament Detection with Hybrid Deep Learning! 🔬**

