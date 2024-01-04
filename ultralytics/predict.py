import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# model = YOLO('runs/multi/80epochs_resume/weights/best.pt')
model = YOLO('runs/multi/80epochs_synthetic_960_resume/weights/best_openvino_model/', task='multi')

model.predict(source='images/VGX1959.jpeg', conf=0.2, iou=0.1, imgsz=960)
# model.predict(source='videos/site_video.mp4', conf=0.2, iou=0.1, imgsz=960, save=True)
