import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# model = YOLO('runs/multi/80epochs_with_weight/weights/best.pt')
model = YOLO('runs/multi/80epochs_ocr/weights/best.pt')
model.predict(source='images/black.jpg', save=True, conf=0.25, iou=0.45, show_labels=True)
