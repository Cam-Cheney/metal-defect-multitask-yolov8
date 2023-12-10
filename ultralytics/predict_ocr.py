import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

model = YOLO('runs/multi/80epochs_ocr/weights/best.pt')
# model = YOLO('runs/detect/all_classes_with_weight/weights/best.pt')
results = model.predict(source='images/VF2073.jpg', save=True)

for i in range(0, len(results), 2):
    # Car colour detection
    car_result = results[i+1][0]
    colours = car_result.names

    # get bounding boxes
    car_bboxes = car_result.boxes.xyxy
    cars = []
    for idx, item in enumerate(car_result.boxes.cls):
        colour = colours[int(item)]
        cars.append([colour, car_bboxes[idx]])


    # OCR
    ocr_result = results[i][0]
    names = ocr_result.names

    # get bounding boxes
    license_plates = []
    char_bboxes = []
    char = []
    bboxes = ocr_result.boxes.xyxy
    for idx, item in enumerate(ocr_result.boxes.cls):
        if names[int(item)] == 'licensePlate':
            license_plates.append(bboxes[idx])
        else:
            char_bboxes.append(bboxes[idx])
            char.append(names[int(item)])


    # Assign license plate to corresponding car
    car_list = []
    for car in cars:
        colour, [out_x1, out_y1, out_x2, out_y2] = car

        temp_bboxes = []
        for license_plate in license_plates:
            x1, y1, x2, y2 = license_plate
            # check if license plate locate within the car
            if out_x1 < x1 and out_y1 < y1 and out_x2 > x2 and out_y2 > y2:
                char_x1 = []
                out_x1, out_y1, out_x2, out_y2 = license_plate

                for item in char_bboxes:
                    x1, y1, x2, y2 = item
                    # check if characters locate within the license plate
                    if out_x1 < x1 and out_y1 < y1 and out_x2 > x2 and out_y2 > y2:
                        char_x1.append(x1)
                        temp_bboxes.append(item)

        # license plate detected
        if len(temp_bboxes) > 0:
            license_plates.remove(license_plate)
            for item in temp_bboxes:
                char_bboxes.remove(item)

            ocr_list = [x for _, x in sorted(zip(char_x1, char))]
            ocr = ''.join(ocr_list)
        else:
            ocr = '-'

        car_list.append([colour, ocr])

    # Logging
    print(f'\nPath: {results[i][0].path}')
    print(f'A total of {len(car_list)} car(s) is found.')
    print(f'{"Colour":^16}{"Plate Number":^16}')
    for car_detail in car_list:
        colour, plate = car_detail
        print(f'{colour:<16}{plate:<16}')
