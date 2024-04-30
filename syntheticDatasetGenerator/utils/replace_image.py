import cv2
import math
import numpy as np
from utils.generateLP import generate_plate
from chinese_licence_plate_generator import img_utils
from chinese_licence_plate_generator import jittering_methods


# make the license plate greyish 
def modifyColour(img):
    mask = (img[:, :, 0] == 0) & (img[:, :, 1] == 0) & (img[:, :, 2] == 0)
    black_color_array = np.full(img.shape, (35, 35, 35), dtype=np.uint8)
    white_colour_array = np.full(img.shape, (180, 180, 180), dtype=np.uint8)
    modified_img = img.copy()
    modified_img[mask] = black_color_array[mask]
    modified_img[~mask] = white_colour_array[~mask]

    return modified_img

# compute the skewing angle of license plate
def compute_skew(src_img):
    if len(src_img.shape) == 3:
        h, w, _ = src_img.shape
    elif len(src_img.shape) == 2:
        h, w = src_img.shape
    else:
        print('upsupported image type')

    img = cv2.medianBlur(src_img, 3)

    edges = cv2.Canny(img,  threshold1 = 30,  threshold2 = 100, apertureSize = 3, L2gradient = True)
    lines = cv2.HoughLinesP(edges, 1, math.pi/180, 30, minLineLength=w / 4.0, maxLineGap=h/4.0)
    angle = 0.0

    cnt = 0
    
    for x1, y1, x2, y2 in lines[0]:
        ang = np.arctan2(y2 - y1, x2 - x1)
        if math.fabs(ang) <= 30: # exclude extreme rotations
            angle += ang
            cnt += 1
    
    if cnt == 0:
        return 0.0

    return (angle/cnt)*180/math.pi

# rotate image according to certain angle
def rotate_image(mat, angle):
    height, width = mat.shape[:2] # image shape has 3 dimensions
    image_center = (width/2, height/2) # getRotationMatrix2D needs coordinates in reverse order (width, height) compared to shape
    
    rotation_mat = cv2.getRotationMatrix2D(image_center, angle, 1.)
    
    # rotation calculates the cos and sin, taking absolutes of those.
    abs_cos = abs(rotation_mat[0,0]) 
    abs_sin = abs(rotation_mat[0,1])
    
    # find the new width and height bounds
    bound_w = int(height * abs_sin + width * abs_cos)
    bound_h = int(height * abs_cos + width * abs_sin)
    
    # subtract old image center (bringing image back to origo) and adding the new image center coordinates
    rotation_mat[0, 2] += bound_w/2 - image_center[0]
    rotation_mat[1, 2] += bound_h/2 - image_center[1]
    
    # rotate image with the new bounds and translated rotation matrix
    rotated_mat = cv2.warpAffine(mat, rotation_mat, (bound_w, bound_h), borderValue=(255,0,0))

    return rotated_mat

# replace the original with synthetic license plate
def replace(ori_img, new_img):
    mask = (new_img[:, :, 0] == 255) & (new_img[:, :, 1] == 0) & (new_img[:, :, 2] == 0)

    # make the image more realistic
    plate = jittering_methods.jittering_color(new_img)
    plate = img_utils.add_noise(plate)
    plate = jittering_methods.jittering_blur(plate)
    new_img = jittering_methods.jittering_scale(plate)

    modified_img = ori_img.copy()
    modified_img[~mask] = new_img[~mask]

    return modified_img

# rotate point to a specific angle
def rotate_point(origin, point, angle):
    ox, oy = origin
    px, py = point

    qx = ox + math.cos(angle) * (px - ox) - math.sin(angle) * (py - oy)
    qy = oy + math.sin(angle) * (px - ox) + math.cos(angle) * (py - oy)
    return qx, qy

# rotate bbox to a specific angle
def rotate_annotation(origin, bboxes, degree):
    rotated_bboxes = []
    for x, y, width, height in bboxes:
        angle = math.radians(degree)
        origin_x, origin_y = origin
        origin_y *= -1

        new_x, new_y = map(lambda x: round(x * 2) / 2, rotate_point(
            (origin_x, origin_y), (x, -y), angle)
        )

        final_x = new_x
        final_y = -new_y

        left_x = x - width / 2
        right_x = x + width / 2
        top_y = y - height / 2
        bottom_y = y + height / 2

        c1 = (left_x, top_y)
        c2 = (right_x, top_y)
        c3 = (right_x, bottom_y)
        c4 = (left_x, bottom_y)

        c1 = rotate_point(origin, c1, angle)
        c2 = rotate_point(origin, c2, angle)
        c3 = rotate_point(origin, c3, angle)
        c4 = rotate_point(origin, c4, angle)

        x_coords, y_coords = zip(c1, c2, c3, c4)
        final_w = round(max(x_coords) - min(x_coords))
        final_h = round(max(y_coords) - min(y_coords))

        rotated_bboxes.append([final_x, final_y, final_w, final_h])
    
    return rotated_bboxes

# translate the bbox due to rotation
def add_translation(bboxes, old_img, new_img):
    old_h, old_w, _ = old_img.shape
    new_h, new_w, _ = new_img.shape

    h_change = new_h - old_h
    w_change = new_w - old_w

    translated_bboxes = []
    for x, y, w, h in bboxes:
        new_x = x + w_change/2
        new_y = y + h_change/2
        translated_bboxes.append([new_x, new_y, w, h])
    
    return translated_bboxes

# resize bbox to a specific size
def resize_annotation(bboxes, old_size, new_size):
    old_height, old_width, _ = old_size
    new_height, new_width, _ = new_size

    resize_bboxes = []
    for x, y, w, h in bboxes:
        new_x = x * (new_width / old_width)
        new_y = y * (new_height / old_height)
        new_w = w * (new_width / old_width)
        new_h = h * (new_height / old_height)
        resize_bboxes.append([new_x, new_y, new_w, new_h])

    return resize_bboxes

# convert xywh to xyxy format
def xywh2xyxy(bboxes):
    xyxy_bboxxes = []
    for x, y, w, h in bboxes:
        x1 = x - w/2
        x2 = x + w/2
        y1 = y + h/2
        y2 = y - h/2

        xyxy_bboxxes.append([int(x1), int(y1), int(x2), int(y2)])

    return xyxy_bboxxes

# main function to skew and replace the original license plate
def skew_replace(ori_img, plate_type):
    # generate synthetic license plate
    new_img, xywh_boxes, plate_number = generate_plate(plate_type)

    # import os
    # xyxy_bboxes = xywh2xyxy(xywh_boxes)
    # box_img = new_img.copy()
    # for idx, (x1, y1, x2, y2) in enumerate(xyxy_bboxes):
    #     cv2.rectangle(box_img, (x1, y1), (x2, y2), color=(0,255,0), thickness=2)
    #     cv2.putText(box_img, plate_number[idx], (x1, y2-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # cv2.imwrite(f"{os.getcwd()}/plate/2box.png", box_img)

    new_img = modifyColour(new_img)
    angle = -1*compute_skew(ori_img)
    if angle < -80 or angle > 80: # avoid extreme angles
        angle = 0
    
    angle = 30
    rotated_img = rotate_image(new_img, angle)
    resize_img = cv2.resize(rotated_img, dsize=(ori_img.shape[1], ori_img.shape[0]))
    modified_img = replace(ori_img, resize_img)

    origin = (new_img.shape[1] / 2, new_img.shape[0] / 2)
    rotated_bboxes = rotate_annotation(origin, xywh_boxes, angle)
    translated_bboxes = add_translation(rotated_bboxes, new_img, rotated_img)
    resized_bboxes = resize_annotation(translated_bboxes, rotated_img.shape, ori_img.shape)

    # plot the synthetic image
    # xyxy_bboxes = xywh2xyxy(resized_bboxes)
    # for idx, (x1, y1, x2, y2) in enumerate(xyxy_bboxes):
    #     cv2.rectangle(modified_img, (x1, y1), (x2, y2), color=(0,255,0), thickness=2)
    #     cv2.putText(modified_img, plate_number[idx], (x1, y2-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # modified_img = cv2.resize(modified_img, (960, 540))
    # cv2.imwrite(f"{os.getcwd()}/plate/4skewed.png", modified_img)
    # cv2.imshow('image', modified_img)
    # cv2.waitKey(0)

    return modified_img, resized_bboxes, plate_number

# read bboxes from txt files
def read_coordinate(path, cls):
    bboxes = []
    with open(path, 'r') as f:
        data = f.readlines()
        for i in range(len(data)):
            if data[i].startswith(cls): # change here
                bboxes.append(data[i])
                bboxes[-1] = bboxes[-1].strip()
                bboxes[-1] = bboxes[-1].split(' ')[1:]
                bboxes[-1] = [float(coordinate) for coordinate in bboxes[-1]]
    
    return bboxes


# testing purpose
if __name__ == '__main__':
    img_type = 'double' # 'single', 'double'

    ori_img = cv2.imread(f'samples/{img_type}.jpg')
    modified_img = ori_img.copy()

    # crop license plate
    # get coordinates
    bboxes = read_coordinate(f'samples/{img_type}.txt', '0')

    # crop images
    img_h, img_w, _ = ori_img.shape
    for xn, yn, wn, hn in bboxes:
        x, y, w, h = xn*img_w, yn*img_h, wn*img_w, hn*img_h
        if h/w > 0.8:
            plate_type = 'double'
        else:
            plate_type = 'single'

        x1, y1, x2, y2 = int(x-w/2), int(y-h/2), int(x+w/2), int(y+h/2)
        crop_img = ori_img[y1:y2, x1:x2]
        replaced_img, resized_bboxes, plate_number = skew_replace(crop_img, plate_type)

        modified_img[y1:y2, x1:x2] = replaced_img

    ori_img = cv2.resize(ori_img, (960, 540))
    modified_img = cv2.resize(modified_img, (960, 540))
    # cv2.imshow('ori_img', ori_img)
    # cv2.imshow('modified_img', modified_img)
    # cv2.waitKey(0)
