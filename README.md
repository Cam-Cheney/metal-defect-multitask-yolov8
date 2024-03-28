# YOLOv8-multi-detection-head
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eUhu0sCu-mOu7GQ5IOZIISJExeWkEPSl?usp=sharing) </br>

This repository is developed for multi-task learning using YOLOv8n backbone with three detection heads. The codebase has been developed with ultralytics==8.0.105 and torch==1.13.1+cu117.

## Setup the Repo
```
# Create a conda environment for yolov8-mtl and activate it
conda create --name yolov8-mtl python=3.8.10 -y
conda activate yolov8-mtl

# install git (if you havent do so)
sudo apt install git

# clone and goto the repo
git clone https://github.com/yinloonkhor/YOLOv8-multi-detection-head.git
cd YOLOv8-multi-detection-head

# install pytorch 1.13.1
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia
```

## How to use the repo
1. [For multi-task setup](https://github.com/yinloonkhor/YOLOv8-multi-detection-head/blob/main/docs/1.%20multi_task.md)
2. [For single-task setup](https://github.com/yinloonkhor/YOLOv8-multi-detection-head/blob/main/docs/2.%20single_task.md)


## Limitations:
1. The code is now hardcoded for three heads
2. We only validated the code for three-heads YOLOv8n multi-task setup 
3. As for now, there are no plan to update the code for multi-task setup other than v8
4. model.val() currently on evaluate on val dataset. If you want to test on test dataset, please swap the file path of val/test in the data.yaml :/
5. There are certain parts in this code which is hardcoded for this implementation. Do modify to implement your idea. The modification is done sequentially as written in guide.txt. Every edited part is commented with ‘# Edited’ for ease of finding.

To address Limitation 1 and 2, you can edit [YOLOv8-multi-detection-head/ultralytics/nn/tasks.py](https://github.com/yinloonkhor/YOLOv8-multi-detection-head/blob/main/ultralytics/nn/tasks.py)

## TODO
- [ ] How to adaptively load number of heads (for YOLOv8n only)
- [ ] model.val fix, so that it can take test dataset instead of val
- [ ] Colab for multi-task training + our data
- [ ] How to dynamically load the weigthage for each detect head loss
