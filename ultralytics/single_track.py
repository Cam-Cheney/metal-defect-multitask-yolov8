import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO
import cv2
import concurrent.futures
import torch

import argparse

# constants
prev_id = 0
count = 1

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

def ocr_grouping(img, results, prev_id, roi, count):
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
    if len(car_list) > 0 and id != prev_id and id != 0:
        colour, ocr = car_list[0]
        ocr = '-' if len(ocr) == 0 else ocr

        txt = f'ID={count}: {colour.capitalize()}, {ocr}'
        cv2.putText(img, txt, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_4)

        prev_id = id
        count += 1
    
    # undetected car colour case
    if len(cars) == 0 and len(license_plates) > 0 and id != prev_id and id != 0:
        plates2 = []
        for license_plate in license_plates:
            plates2 = get_plate_info(license_plate, char_bboxes, char_names, plates2)

        car_list2 = []
        _, car_list2 = arrange_characters(roi, plates2, license_plates, char_bboxes, car_list=car_list2)

        if car_list2:
            ocr = car_list2[0][1]

            txt = f'ID={count}: -, {ocr}'
            cv2.putText(img, txt, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_4)

            prev_id = id
            count += 1

    return img, prev_id, count

# get input argument
parser = argparse.ArgumentParser()
parser.add_argument('--webcam', action='store_true', help='use webcam')               # webcam usually is 0
parser.add_argument('--camera', type=int, default=None, help='camera port number')    # you can find it using find_port.py
parser.add_argument('--video-file', type=str, default=None, help='video filenames')   # example: "dataset_cam1.mp4"
parser.add_argument('--rtsp', type=str, default=None, help='rtsp link')               # example: "rtsp://192.168.1.136:8554/"
# parser.add_argument('--youtube', type=str, default=None, help='youtube link')         # example: "http://www.youtube.com/watch?v=q0kPBRIPm6o"
parser.add_argument('--roi-xyxy', type=str, default=None, help='x1y1x2y2 of geofencing region of interest (in range 0 to 1), i.e.: [0.3,0.5,0.3,0.5]')
parser.add_argument('--stream-idx', type=int, default=0, help='Index for this video streaming')
opt = parser.parse_args()

# Define the source
WEBCAM = opt.webcam
CAMERA = opt.camera
VIDEO_FILE = opt.video_file
RTSP = opt.rtsp
# YOUTUBE = opt.youtube # need ssl to be set


# load video source
if WEBCAM:
   cap = cv2.VideoCapture(0) # usually webcam is 0
elif CAMERA is not None: 
   cap = cv2.VideoCapture(CAMERA)
elif VIDEO_FILE:
   cap = cv2.VideoCapture(VIDEO_FILE)
elif RTSP:
   cap = cv2.VideoCapture(RTSP)
# elif YOUTUBE:
#    video = pafy.new(YOUTUBE)
#    best = video.getbest(preftype="mp4")
#    cap = cv2.VideoCapture(best.url)   
else:
   assert False, "You do not specificy input video source!"

# resize your input video frame size (smaller -> faster, but less accurate)
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))
resize_width = 1280   # Adjust based on your needs
resize_height = 720  # Adjust based on your needs
if frame_width > 0:
   resize_height = int((resize_width / frame_width) * frame_height)


# Load the YOLO model
chosen_model = YOLO("runs/multi/40epochs_synthetic_960_5set_resume20_631/weights/best.pt")  # Adjust model version as needed


# predict
def predict(chosen_model, img, conf):
   results = chosen_model.track(img, verbose=False, stream=True, conf=conf, iou=0.1, imgsz=960)

   return results


# predict and detect
def predict_and_detect(chosen_model, img, prev_id, count, conf=0.2):
    # region of interest (ROI) for car
    height, width, _ = img.shape
    y_bottom = int(height * 0.98)
    x_right = int(width * 0.8)
    y_top = int(height * 0.4)
    x_left = int(width * 0.1)

    cv2.rectangle(img, (x_left, y_top), (x_right, y_bottom), (255, 0, 0), 1)
    crop_frame = img[y_top:y_bottom, x_left:x_right]

    # ROI for license plate in crop_img
    height2, width2, _ = crop_frame.shape
    y_bottom3 = int(height2 * 0.87)
    x_right3 = int(width2 * 0.72)
    y_top3 = int(height2 * 0.42)
    x_left3 = int(width2 * 0.28)
    cv2.rectangle(crop_frame, (x_left3, y_top3), (x_right3, y_bottom3), (0, 0, 255), 1)

    gen_results = predict(chosen_model, crop_frame, conf=conf)
    results = list(gen_results)

    img, prev_id, count = ocr_grouping(img, results, prev_id, [(x_left3, y_top3), (x_right3, y_bottom3)], count)

    # Visualize the results on the frame
    annotated_frame = results[1][0].plot()

    img[y_top:y_bottom, x_left:x_right] = annotated_frame
    annotated_frame = cv2.resize(img, (960, 540))

    return annotated_frame, results


# process frame
def process_frame(frame, prev_id, count):
   result_frame, _ = predict_and_detect(chosen_model, frame, prev_id, count)
   return result_frame

import time

# main
def main():
   skip_frames = 2  # Number of frames to skip before processing the next one
   frame_count = 0
   with concurrent.futures.ThreadPoolExecutor() as executor:
       start_time = time.time()

       while True:
           ret, frame = cap.read()
           if not ret:
               break
           frame_count = 1+frame_count
           if frame_count % skip_frames != 0:
               continue  # Skip this frame

           # Submit the frame for processing
           future = executor.submit(process_frame, frame, prev_id, count)
           result_frame = future.result()

           # Display the processed frame
           cv2.imshow("Processed Frame", result_frame)
           if cv2.waitKey(1) & 0xFF == ord('q'):
               break

   end_time = time.time()
   time_difference = end_time - start_time
   print(f'FPS: {frame_count/time_difference}')

   cap.release()
   cv2.destroyAllWindows()

if __name__ == "__main__":
   main()
