# YOLOv8 Dual-Head Metal Defect Detection
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1eUhu0sCu-mOu7GQ5IOZIISJExeWkEPSl?usp=sharing) </br>

This fork adapts the original multi-task YOLOv8n project to metal-defect inspection. A shared YOLOv8n backbone feeds two independent detection heads:

```text
Input image -> shared YOLOv8n backbone -> Head 1: thread
                                      -> Head 2: collision_damage
```

Both heads currently contain one class. The shared backbone can learn from both tasks while each head keeps its own detection output.

The codebase is based on `ultralytics==8.0.105`. For an RTX 4060 Windows machine, use PyTorch 2.0.1 with CUDA 11.8.

## Setup the Repo
```
# Create a conda environment for yolov8-mtl and activate it
conda create --name yolov8-mtl python=3.8.10 -y
conda activate yolov8-mtl

# clone and go to the repo
git clone https://github.com/Cam-Cheney/metal-defect-multitask-yolov8.git
cd metal-defect-multitask-yolov8

# install PyTorch with CUDA 11.8
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia

# install other dependencies
pip install -r requirements.txt 
```

## How to use the repo?
1. [For multi-task setup](docs/1.%20multi_task.md)
2. [For single-task setup](docs/2.%20single_task.md)


## Limitations:
1. The current model is configured for exactly two detection heads.
2. This first-stage loader retains the upstream aligned-image assumption: both tasks use the same image set with separate label folders.
3. Training on two independent product-image datasets with task-aware loss routing is planned for the next stage.
4. Multi-task support is limited to YOLOv8 in this codebase.
5. `model.val()` currently evaluates the configured `val` split. Change the dataset YAML when evaluating the test split.

## TODO
- [ ] Add task-aware batches for separate tapping and collision-damage image sets
- [ ] Make the number of detection heads fully configurable
- [ ] model.val fix, so that it can take test dataset instead of val
- [ ] Colab for multi-task training + our data
- [ ] Configure per-task loss weights from YAML
