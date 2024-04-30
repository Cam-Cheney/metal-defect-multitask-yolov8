import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# Load a model
# model = YOLO('models/v8/yolov8-multi.yaml', task='multi').load('yolov8n.pt')  # build a new model from scratch
model = YOLO('runs_new/multi/80epochs_synthetic/weights/best.pt')

# Train the model
model.train(data='datasets/multi2.yaml', batch=12, epochs=80, imgsz=960, task='multi')

