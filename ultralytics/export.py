import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('runs/multi/80epochs_synthetic_960_resume/weights/best.pt')
model.export(format="openvino", dynamic=True, half=False)
