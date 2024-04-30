import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# model = YOLO('runs/multi/40epochs_synthetic_960_5set_resume20_631/weights/best.pt') # Validate the model
model = YOLO('runs_new/multi/80epochs_resume80_811_frozen_backbone/weights/last.pt')

model.val(data='datasets/multi2.yaml', task='multi', conf=0.2, iou=0.1, imgsz=960)
# model.val(data='/home/tham/Desktop/LP/data.yaml', conf=0.2, iou=0.1, imgsz=640)
