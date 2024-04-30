import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO
import cv2
import concurrent.futures
import torch

import argparse

# get input argument
parser = argparse.ArgumentParser()
parser.add_argument('--webcam', action='store_true', help='use webcam')               # webcam usually is 0
parser.add_argument('--camera', type=int, default=None, help='camera port number')    # you can find it using find_port.py
parser.add_argument('--video-file', type=str, default=None, help='video filenames')   # example: "dataset_cam1.mp4"
parser.add_argument('--rtsp', type=str, default=None, help='rtsp link')               # example: "rtsp://192.168.1.136:8554/"
# parser.add_argument('--youtube', type=str, default=None, help='youtube link')         # example: "http://www.youtube.com/watch?v=q0kPBRIPm6o"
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
   gen_results = chosen_model.predict(img, verbose=False, stream=True, conf=conf, iou=0.1, imgsz=960)

   return list(gen_results)

def ocr_grouping(results):
    # Car colour detection
    car_result = results[2][0]
    colours = car_result.names

    # get car bounding boxes
    car_bboxes = car_result.boxes.xyxy
    cars = []
    for idx, item in enumerate(car_result.boxes.cls):
        colour = colours[2][int(item)]
        cars.append([colour, car_bboxes[idx]])


    # License plate detection
    license_plate_result = results[1][0]

    # get license plate bounding boxes
    license_plates = license_plate_result.boxes.xyxy.tolist()


    # OCR
    ocr_result = results[0][0]
    names = ocr_result.names[0]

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

# predict and detect
def predict_and_detect(chosen_model, img, conf=0.2):
   results = predict(chosen_model, img, conf=conf)

   # organise car details
   car_list = ocr_grouping(results)

   # Logging and add caption
   for idx, car in enumerate(car_list):
      colour, ocr = car
      txt = f'{colour.capitalize()}: {ocr}'
      cv2.putText(img, txt, (50, 50 + idx*50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_4) 

   img = cv2.resize(img, (960, 540))

   return img, results


# process frame
def process_frame(frame):
   result_frame, _ = predict_and_detect(chosen_model, frame)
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
           future = executor.submit(process_frame, frame)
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
