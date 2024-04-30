import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO
import torch
import cv2

def ocr_grouping(results):
    # Car colour detection
    car_result = results[2][0]
    colours = car_result.names

    # get car bounding boxes
    car_bboxes = car_result.boxes.xyxy
    cars = []
    for idx, item in enumerate(car_result.boxes.cls):
        colour = colours[int(item)]
        cars.append([colour, car_bboxes[idx]])


    # License plate detection
    license_plate_result = results[1][0]

    # get license plate bounding boxes
    license_plates = license_plate_result.boxes.xyxy.tolist()


    # OCR
    ocr_result = results[0][0]
    names = ocr_result.names

    # get characters bounding boxes
    char_bboxes = []
    char_names = []
    bboxes = ocr_result.boxes.xyxy
    for idx, item in enumerate(ocr_result.boxes.cls):
        char_bboxes.append(bboxes[idx])
        char_names.append(names[int(item)])


    # Assign license plate to corresponding car
    car_list = []
    for car in cars:
        colour, [out_x1_car, out_y1_car, out_x2_car, out_y2_car] = car

        plates = []
        for license_plate in license_plates:
            x1, y1, x2, y2 = license_plate
            temp_bboxes, temp_names = [], []

            # check if license plate locate within the car
            if out_x1_car < x1 and out_y1_car < y1 and out_x2_car > x2 and out_y2_car > y2:
                out_x1_license, out_y1_license, out_x2_license, out_y2_license = license_plate

                # check plate type
                w = out_x2_license-out_x1_license
                h = out_y2_license-out_y1_license
                if h/w > 0.6:
                    plate_type = 'double'
                else:
                    plate_type = 'single'

                # get car plate
                for idx, item in enumerate(char_bboxes):
                    x1, y1, x2, y2 = item
                    # check if characters locate within the license plate
                    if out_x1_license < x1 and out_y1_license < y1 and out_x2_license > x2 and out_y2_license > y2:
                        temp_bboxes.append(item)
                        temp_names.append(char_names[idx])
                
                plates.append([license_plate, temp_bboxes, temp_names, plate_type])


        # license plate detected
        for license_plate, temp_bboxes, temp_names, plate_type in plates:
            x1, y1, x2, y2 = license_plate
            license_plates.remove(license_plate)
            char_bboxes = [tensor for tensor in char_bboxes if not any(torch.equal(tensor, remove_tensor) for remove_tensor in temp_bboxes)]
            char_x1 = [x[0] for x in temp_bboxes]

            if plate_type == 'single':
                ocr_list = [x for _, x in sorted(zip(char_x1, temp_names))]
                ocr = ''.join(ocr_list)
            else:    
                char_y2 = [x[-1] for x in temp_bboxes]
                upper_x1, lower_x1 = [], []
                upper_names, lower_names = [], []

                h = y2-y1
                middle = license_plate[1] + h/2
                for idx, item in enumerate(char_y2):
                    if item < middle:
                        upper_x1.append(char_x1[idx])
                        upper_names.append(temp_names[idx])
                    else:
                        lower_x1.append(char_x1[idx])
                        lower_names.append(temp_names[idx])

                upper_ocr = [x for _, x in sorted(zip(upper_x1, upper_names))]
                lower_ocr = [x for _, x in sorted(zip(lower_x1, lower_names))]
                ocr = ''.join(upper_ocr) + ''.join(lower_ocr)

            car_list.append((colour, ocr))
            
        if len(plates) == 0:
            ocr = '-'
            car_list.append((colour, ocr))

    return car_list


# model prediction
model = YOLO('runs/multi/40epochs_synthetic_960_5set_resume20_631/weights/best.pt')
results = model.predict(source='images/VGX1959.jpeg', conf=0.2, iou=0.1, imgsz=960)
# gen_results = model.predict(source='videos/video.mp4', verbose=False, stream=True, conf=0.2, iou=0.1, imgsz=960)
# results = list(gen_results)

# calculate fps
fps = 1/(sum(results[0][0].speed.values())*10**-3)
print(f'FPS: {fps}')

# organise car details
car_list = ocr_grouping(results)

# Logging
source_type = results[0][0].path.strip("'").split('.')[-1]
if source_type != 'mp4':
    print(f'\nPath: {results[0][0].path}')
    print(f'A total of {len(car_list)} car(s) is found.')
    print(f'{"Colour":^16}{"Plate Number":^16}')
    for car in car_list:
        colour, ocr = car
        print(f'{colour.capitalize():<16}{ocr:<16}')

    # save image
    plotted = results[1][0].plot()
    txt = f'{colour.capitalize()}: {ocr}'
    plotted = cv2.putText(plotted, txt, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_4)

    cv2.imwrite('result.jpg', plotted)
