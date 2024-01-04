import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)
# model = YOLO('runs/detect/80epochs_synthetic/best.pt')

# Train the model
model.train(data="/home/tham/Desktop/roboflow_ocr4/data.yaml", batch=12, epochs=80, imgsz=640, val=True)
