# YOLOv8-multi-detection-head

This repository is developed for multi-task learning using YOLOv8n backbone with two detection heads. The codebase has been developed with ultralytics==8.0.105 and torch==1.13.1+cu117.


## Download the data
```
mkdir carData
cd carData
curl -L "https://universe.roboflow.com/ds/tpL5EebrW2?key=KrfCdxuVCx" > roboflow.zip
unzip roboflow.zip
rm roboflow.zip
cd ../
```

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

- Install dependencies
```
# install pytorch 1.13.1
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia

# install remaining requirements
# pip install ultralytics==8.0.105 # do not install, use the provided ultralytics in our repo
```
