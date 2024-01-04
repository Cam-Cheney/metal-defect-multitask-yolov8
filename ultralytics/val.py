import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('runs/detect/80epochs_resume_all/weights/best.pt') # Validate the model

# model.val(data='datasets/multi.yaml', task='multi', conf=0.2, iou=0.1, imgsz=960)
model.val(data='/home/tham/Desktop/roboflow_ocr2/data.yaml', conf=0.2, iou=0.1)
