import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('runs/multi/40epochs_synthetic_960_5set_resume20_631/weights/best.pt')
# model = YOLO('runs/multi/40epochs_synthetic_960_5set_resume20_631/weights/best_openvino_model/', task='multi')

model.predict(source='images/VGX1959.jpeg', conf=0.2, iou=0.1, imgsz=960)
# model.predict(source='videos/video.mp4', conf=0.2, iou=0.1, imgsz=960)
