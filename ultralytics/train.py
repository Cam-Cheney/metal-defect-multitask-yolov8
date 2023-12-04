import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# Load a model
model = YOLO('models/v8/yolov8-multi2.yaml', task='multi').load('yolov8n.pt')  # build a new model from scratch

# Train the model
model.train(data='datasets/multi2.yaml', batch=12, epochs=80, imgsz=(640,640), name='yolo_multi', val=True, task='multi')
