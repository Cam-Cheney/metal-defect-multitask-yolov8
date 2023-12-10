import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('runs/multi/80epochs_ocr/weights/best_openvino_model/', task='multi')
model.predict(source='images/VF2073.jpg', save=True, conf=0.25, iou=0.45, show_labels=True)
