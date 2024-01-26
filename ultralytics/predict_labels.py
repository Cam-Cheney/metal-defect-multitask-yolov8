import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('runs_v2/multi/40epochs_synthetic_960_5set_resume20_631/weights/best.pt')

results = model.predict(source='/home/tham/Desktop/newData/images/', conf=0.2, iou=0.1, imgsz=960)

path = '/home/tham/Desktop/newData/labels/'
for i in range(len(results)):
    name = results[i][0].path.split('/')[-1].replace('.jpg', '.txt')
    cls = results[i][0].boxes.cls
    boxes = results[i][0].boxes.xywhn
    
    names = len(results[i][0].names)
    if names == 34:
        temp = 0
    elif names == 1:
        temp = 34
    else:
        temp = 34+1

    with open(path+name, 'a+') as f:
        for j in range(len(cls)):
            f.write(f"{str(int(cls[j])+temp)} {' '.join([str(k) for k in boxes[j].tolist()])}\n")
