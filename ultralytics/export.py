import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('/home/tham/Desktop/Combine/runs/multi/80epochs_with_weight/weights/best.pt')  # Validate the model
model.export(format="openvino", dynamic=True, half=False)
