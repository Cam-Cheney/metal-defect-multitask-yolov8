## Setup Multi-Task Dataset

1. Synthetic Dataset Generator
   ### Setup
   Install dependencies
   ```
   pip install opencv-python==4.9.0.80
   pip install trdg==1.8.0
   pip install imutils==0.5.4
   ```

   Create synthetic dataset
   ```
   # Input directory must be in YOLOv8 format with data.yaml file
   python datasetGenerator.py -i /home/tham/Desktop/roboflow_original/
   ```
   ```
   # Change the number of synthetic image per input image
   python datasetGenerator.py -i /home/tham/Desktop/roboflow_original/ -n 5
   ```
   - /roboflow_original_synthetic folder will be created
2. Arrange Multi-Task Dataset
   - Include head-name and each head classes in [heads.txt](https://github.com/yinloonkhor/YOLOv8-multi-detection-head/blob/main/multiDatasetGenerator/heads.txt) in advance
   ```
   # Head-name separated by comma
   # Classes of first head
   # Classes of second head
   # Classes of third head
   ```  
   
   ```
   # Input directory must be in YOLOv8 format with data.yaml file
   python arrangeMulti.py -i /home/tham/Desktop/roboflow_original_synthetic/
   ```

### Workflow
- Label dataset using Roboflow and export the dataset with all images in train set
- Create synthetic dataset by referring to step 1
- Upload the synthetic dataset to Roboflow again for train test split and augmentation
- Augmentation settings:
  ```
  -	Preprocessing
    o	Auto-Orient: Applied
  -	Augmentations
    o	Outputs per training example: 3
    o	Brightness: Between -25% and +25%
    o	Exposure: Between -15% and +15%
    o	Blur: Up to 0.7px
  ```
- Export the augmented dataset
- Arrange into the required format using step 2
