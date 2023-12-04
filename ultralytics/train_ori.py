import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# Load a model
model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

# Train the model
model.train(data="/home/tham/Desktop/roboflow_dataset/data.yaml", batch=12, epochs=80, imgsz=(640,640), val=True)  # train the model
# model.train(data="/home/tham/Desktop/license_plate_only/data.yaml", batch=12, epochs=80, imgsz=(640,640), val=True)  # train the model
# model.train(data="/home/tham/Desktop/coloured_car_only/data.yaml", batch=12, epochs=80, imgsz=(640,640), val=True)  # train the model
