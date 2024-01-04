import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# Load a model
model = YOLO('models/v8/yolov8-multi.yaml', task='multi').load('yolov8n.pt')  # build a new model from scratch
# model = YOLO('runs/multi/80epochs_1_synthetic/weights/best.pt')

# Train the model
model.train(data='datasets/multi.yaml', batch=12, epochs=80, imgsz=960, val=True, task='multi')
