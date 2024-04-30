import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO
import torch
import cv2


def get_plate_info(license_plate, char_bboxes, char_names, plates):
    temp_bboxes, temp_names = [], []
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

    return plates

def arrange_characters(roi, plates, license_plates, char_bboxes, colour='-', car_list=[]):
    # ROI for license plate in crop_img
    [(x_left, y_top), (x_right, y_bottom)] = roi

    # license plate detected
    for license_plate, temp_bboxes, temp_names, plate_type in plates:
        x1, y1, x2, y2 = license_plate

        # check if the license plate locate within ROI
        if x1 > x_left and y1 > y_top and x2 < x_right and y2 < y_bottom:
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
    
    return license_plates, car_list

def ocr_grouping(results, prev_id, roi, ocr):
    # Car colour detection
    car_result = results[2][0]
    colours = car_result.names[2]

    # get car bounding boxes
    car_bboxes = car_result.boxes.xyxy
    cars = []
    for idx, item in enumerate(car_result.boxes.cls):
        colour = colours[int(item)]
        cars.append([colour, car_bboxes[idx]])


    # License plate detection
    license_plate_result = results[1][0]
    id = 0 if license_plate_result.boxes.id is None else int(license_plate_result.boxes.id[0])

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
        char_names.append(names[0][int(item)])

    # Assign license plate to corresponding car
    car_list = []
    for car in cars:
        colour, [out_x1_car, out_y1_car, out_x2_car, out_y2_car] = car

        plates = []
        for license_plate in license_plates:
            x1, y1, x2, y2 = license_plate

            # check if license plate locate within the car
            if out_x1_car < x1 and out_y1_car < y1 and out_x2_car > x2 and out_y2_car > y2:
                plates = get_plate_info(license_plate, char_bboxes, char_names, plates)

        license_plates, car_list = arrange_characters(roi, plates, license_plates, char_bboxes, colour=colour, car_list=car_list)


    # Logging
    if len(car_list) > 0 and id != 0:
        colour, ocr = car_list[0]
        ocr = '-' if len(ocr) == 0 else ocr
        if id != prev_id:
            print(f'ID={id}: {colour.capitalize()}, {ocr}')
        cv2.putText(frame, f'ID={id}: {colour.capitalize()}, {ocr}', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_4) 

        prev_id = id
    
    # undetected car colour case
    if len(cars) == 0 and len(license_plates) > 0 and id != 0:
        plates2 = []
        for license_plate in license_plates:
            plates2 = get_plate_info(license_plate, char_bboxes, char_names, plates2)

        car_list2 = []
        _, car_list2 = arrange_characters(roi, plates2, license_plates, char_bboxes, car_list=car_list2)

        if car_list2:
            ocr = car_list2[0][1]
            if id != prev_id:
                print(f'ID={id}: -, {ocr}')
            cv2.putText(frame, f'ID={id}: -, {ocr}', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_4) 

            prev_id = id
    
    return prev_id, ocr

# model prediction
model = YOLO('runs/multi/40epochs_synthetic_960_5set_resume20_631/weights/best.pt')
# model = YOLO('runs/multi/80epochs_resume_960_full/weights/best_openvino_model/', task='multi')

# Open the video file
video_path = "videos/video.mp4"
# video_path = 'rtsp://localhost:8554/'
cap = cv2.VideoCapture(video_path)

# start webcam
# cap = cv2.VideoCapture(0)
# fourcc = cv2.VideoWriter_fourcc(*'YUYV')
# cap.set(cv2.CAP_PROP_FOURCC, fourcc)
# cap.set(3, 1920)
# cap.set(4, 1080)

# constants
prev_id = 0
count = 1

frame_count = 0
ocr = ''

frame_width = 1920
frame_height = 1080
fps = 30

# initialize the FourCC and a video writer object
fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
output = cv2.VideoWriter('video.mp4', fourcc, fps, (frame_width, frame_height))

import time 

start_time = time.time()

# Loop through the video frames
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        frame_count += 1
        # region of interest (ROI) for car
        height, width, _ = frame.shape

        y_bottom = int(height * 0.98)
        x_right = int(width * 0.8)
        y_top = int(height * 0.4)
        x_left = int(width * 0.1)

        cv2.rectangle(frame, (x_left, y_top), (x_right, y_bottom), (255, 0, 0), 1)
        crop_frame = frame[y_top:y_bottom, x_left:x_right]

        # ROI for license plate
        # y_bottom2 = int(height * 0.9)
        # x_right2 = int(width * 0.6)
        # y_top2 = int(height * 0.65)
        # x_left2 = int(width * 0.3)
        # cv2.rectangle(frame, (x_left2, y_top2), (x_right2, y_bottom2), (0, 255, 0), 1)

        # ROI for license plate in crop_img
        height2, width2, _ = crop_frame.shape
        y_bottom3 = int(height2 * 0.87)
        x_right3 = int(width2 * 0.72)
        y_top3 = int(height2 * 0.42)
        x_left3 = int(width2 * 0.28)
        cv2.rectangle(crop_frame, (x_left3, y_top3), (x_right3, y_bottom3), (0, 0, 255), 1)

        # Run YOLOv8 tracking on the frame, persisting tracks between frames
        gen_results = model.track(crop_frame, persist=True, verbose=False, stream=True, conf=0.2, iou=0.1, imgsz=960)
        results = list(gen_results)

        # display fps
        fps = 1/(sum(results[0][0].speed.values())*10**-3)
        cv2.putText(frame, f'FPS: {fps:.2f}', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_4) 

        prev_id, ocr = ocr_grouping(results, prev_id, [(x_left3, y_top3), (x_right3, y_bottom3)], ocr)

        # Visualize the results on the frame
        annotated_frame = results[1][0].plot()
        frame[y_top:y_bottom, x_left:x_right] = annotated_frame
        annotated_frame = cv2.resize(frame, (960, 540))
        # annotated_frame = cv2.resize(annotated_frame, (960, 540))

        output.write(frame)

        # Display the annotated frame
        cv2.imshow("YOLOv8 Tracking", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # Break the loop if the end of the video is reached
        break

end_time = time.time()
time_difference = end_time - start_time
print(f'FPS: {frame_count/time_difference}')

# Release the video capture object and close the display window
cap.release()
cv2.destroyAllWindows()
