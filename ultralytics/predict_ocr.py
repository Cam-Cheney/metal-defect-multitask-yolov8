import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

# model = YOLO('runs/multi/80epochs_with_weight/weights/best.pt')
model = YOLO('runs/multi/80epochs_ocr/weights/best.pt')
# model = YOLO('runs/detect/all_classes_with_weight/weights/best.pt')
results = model.predict(source='images/black.jpg', conf=0.25, iou=0.45, save=True)

car_result = results[1][0]
# print(car_result.boxes.cls)

# OCR
ocr_result = results[0][0]
names = ocr_result.names

# get bounding boxes
license_plate = None
char_bboxes = []
char = []
bboxes = ocr_result.boxes.xyxy
for idx, item in enumerate(ocr_result.boxes.cls):
    if names[int(item)] == 'licensePlate':
        license_plate = bboxes[idx]
    else:
        char_bboxes.append(bboxes[idx])
        char.append(names[int(item)])

char_x1 = []
out_x1, out_y1, out_x2, out_y2 = license_plate
for x1, y1, x2, y2 in char_bboxes:
    # check if characters locate within the license plate
    if out_x1 < x1 and out_y1 < y1 and out_x2 > x2 and out_y2 > y2:
        char_x1.append(x1)

ocr = [x for _, x in sorted(zip(char_x1, char))]
print(f"Car plate: {''.join(ocr)}")
