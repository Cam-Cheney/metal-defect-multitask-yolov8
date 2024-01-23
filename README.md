# YOLOv8-multi-detection-head
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eUhu0sCu-mOu7GQ5IOZIISJExeWkEPSl?usp=sharing) </br>

This repository is developed for multi-task learning using YOLOv8n backbone with two detection heads. The codebase has been developed with ultralytics==8.0.105 and torch==1.13.1+cu117.

## Download the Repo

- Create a conda environment for yolov8-mtl and activate it
```
conda create --name yolov8-mtl python=3.8.10 -y
conda activate yolov8-mtl
```

- Install git
```
sudo apt install git
```

- Clone the repository
```
git clone https://github.com/yinloonkhor/YOLOv8-multi-detection-head.git
```

- Goto cloned folder (we will do everything in this folder)
```
cd YOLOv8-multi-detection-head
```

## Download the data
Assuming you are in YOLOv8-multi-detection-head
```
wget --load-cookies /tmp/cookies.txt "https://docs.google.com/uc?export=download&confirm=$(wget --quiet --save-cookies /tmp/cookies.txt --keep-session-cookies --no-check-certificate 'https://docs.google.com/uc?export=download&id=1sHyEVPbnxAo73WtAO9uheF3UvjQtmE6c' -O- | sed -rn 's/.*confirm=([0-9A-Za-z_]+).*/\1\n/p')&id=1sHyEVPbnxAo73WtAO9uheF3UvjQtmE6c" -O datasets.zip && rm -rf /tmp/cookies.txt

unzip datasets.zip -d datasets
```

## TBC

- Install dependencies
```
# install pytorch 1.13.1
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia

# install remaining requirements
# pip install ultralytics==8.0.105 # do not install, use the provided ultralytics in our repo
```
# NEW

### Dataset format
```
The id represent the correspondence relation
├─dataset root
│ ├─images
│ │ ├─train
│ │ ├─val
│ │ ├─test
│ ├─detection-ocr
│ │ ├─labels
│ │ │ ├─train
│ │ │ ├─val
│ │ │ ├─test
│ ├─detection-license-plate
│ │ ├─labels
│ │ │ ├─train
│ │ │ ├─val
│ │ │ ├─test
│ ├─detection-car-colour
│ │ ├─labels
│ │ │ ├─train
│ │ │ ├─val
│ │ │ ├─test
```
