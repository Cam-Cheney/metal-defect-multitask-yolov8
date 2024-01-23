# YOLOv8-multi-detection-head
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eUhu0sCu-mOu7GQ5IOZIISJExeWkEPSl?usp=sharing) </br>

This repository is developed for multi-task learning using YOLOv8n backbone with two detection heads. The codebase has been developed with ultralytics==8.0.105 and torch==1.13.1+cu117.

Limitations:
- [ ] currently we only validate for YOLOv8n multi-task setup
- [ ] as for now, there are no plans to update the code for multi-task setup other than v8

## Setup the Repo
```
# Create a conda environment for yolov8-mtl and activate it
conda create --name yolov8-mtl python=3.8.10 -y
conda activate yolov8-mtl

# install git (if you haven do so)
sudo apt install git

# clone and goto the repo
git clone https://github.com/yinloonkhor/YOLOv8-multi-detection-head.git
cd YOLOv8-multi-detection-head

# install pytorch 1.13.1
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia
```

<details><summary> ## Multi-head setting (example) </summary>

1. Dataset format
- Dataset format for multi-task
```
YOLOv8-multi-detection-head
├── ultralytics
├── datasets
│   ├── images
│   │   ├── train
│   │   ├── val
│   │   ├── test
│   ├── detection-ocr            (Head 1 for Task 1)
│   │   ├── labels
│   │   │   ├── train
│   │   │   ├── val
│   │   │   ├── test
│   ├── detection-license-plate  (Head 2 for Task 2)
│   │   ├── labels
│   │   │   ├── train
│   │   │   ├── val
│   │   │   ├── test
│   ├── detection-car-colour     (Head 3 for Task 3)
│   │   ├── labels
│   │   │   ├── train
│   │   │   ├── val
│   │   │   ├── test
```

2. Setup dataset config
- please change ```path```, ```labels_list```, ```tnc```, ```nc_list``` accordingly
- then, list out all the names for your classes under ```names```

```
# Train/val/test sets as 1) dir: path/to/imgs, 2) file: path/to/imgs.txt, or 3) list: [path/to/imgs1, path/to/imgs2, ..]
path: /home/tham/Desktop/carData4  # TODO: absolute path to your datasets

# Train/val/test image paths for all tasks
train: ../images/train             # train images for object detection (relative to 'path')
val: ../images/val                 # val images for object detection   (relative to 'path')
test: ../images/test               # test images for object detection  (relative to 'path') (optional)

labels_list:                       # TODO: must follow the exact naming and sequence in your dataset folder <YOLOv8-multi-detection-head/datasets>
  - detection-ocr 
  - detection-license-plate
  - detection-car-colour

tnc: 41  # number of classes       # TODO: total number of classes
nc_list: [34, 1, 6]                # TODO: number of classes for each head/task
map: [None, None, None]            # TODO: if you have N number of heads, then change to N number of None

# Classes for all tasks            # TODO: list down the names for each class ID
names:
  0: 0
  1: 1
  2: 2
    .
    .
    .
  10: A
  11: B
  12: C
    .
    .
    .
  40: white
```

3. Setup model config
- For example, our model config is: ```YOLOv8-multi-detection-head/ultralytics/models/v8/yolov8-multi.yaml```
- Change ```tnc``` to the total number of class (sum of all tasks) </br>
&nbsp;&nbsp;![multi_tnc](https://github.com/yinloonkhor/YOLOv8-multi-detection-head/blob/main/assets/multi_tnc.png?raw=true)
- Change the class number for each head you have
- In our case, our Head (1, 2, 3) has (34, 1, 6) classes, respectively </br>
&nbsp;&nbsp;![multi_detect_head](https://github.com/yinloonkhor/YOLOv8-multi-detection-head/blob/main/assets/multi_detect_head.png?raw=true)

4. Training
- Inside ```train.py```, create ```YOLO=model(<your_multitask_model_yaml>, task='multi')``` using your .yaml model config file
- make sure you set ```task='multi'``` in ```model.train()```
```
import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# Load a model
model = YOLO('models/v8/yolov8-multi.yaml', task='multi').load('yolov8n.pt')  # build a new model and load pretrained COCO weights

# Train the model
model.train(data='datasets/multi.yaml', batch=12, epochs=40, imgsz=960, val=True, task='multi')
```
 

5. Testing (test or val)
- The trained model will be saved in ```runs/detect/FOLDER/weights/best.pt```
- Inside ```val.py```, load the model using ```YOLO('runs/detect/FOLDER/weights/best.pt')```
```
import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# load your model with weights
model = YOLO('runs/detect/80epochs_resume_all/weights/best.pt') # Validate the model

# validate on your dataset
model.val(data='datasets/multi.yaml', task='multi', conf=0.2, iou=0.1, imgsz=960)
```

6. Inference

</details>
