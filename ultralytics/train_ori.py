import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)
# model = YOLO('runs/detect/20epochs_synthetic_OCR_640/weights/best.pt')

# Train the model
model.train(data="/home/tham/Desktop/LP/data.yaml", batch=12, epochs=80, imgsz=960, val=True)
