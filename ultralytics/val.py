import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('/home/tham/Desktop/Combine/runs/multi/80epochs_with_weight/weights/best.pt') # Validate the model
model.val(data='datasets/multi.yaml', task='multi', iou=0.6, conf=0.001, imgsz=(640,640))
