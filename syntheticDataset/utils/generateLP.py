import random
import os
import cv2
import numpy as np
from imutils import contours
from trdg.generators import GeneratorFromStrings

# convert mm to pixel
def mm2pix(mm):
    return int(mm*3.77952755906)

# get character bbox from synthetic image
def getbbox(image, plate, font, plate_type='single'):
    buffer = 2
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    cnts = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    (cnts, _) = contours.sort_contours(cnts, method="left-to-right")

    name = plate.replace(' ', '')

    # correct character labelling for double license plate
    double_name = ''
    for i, num in enumerate(name[3:]):
        double_name += num
        if i != 3:
            double_name += name[i]

    if font in ['BebasNeue.ttf', 'GrandJunction.ttf', 'HelveticaNowMicro.ttf', 'PaloCompressedMedium.ttf']:
        char_list = list(double_name)  
        char_list[1], char_list[2] = char_list[2], char_list[1]
        double_name = "".join(char_list)  

    bbox = []
    for i, c in enumerate(cnts):
        x, y, w, h = cv2.boundingRect(c)
        x, y, w, h = x-buffer, y-buffer, w+(buffer*2), h+(buffer*2)

        # if plate_type == 'single':
        #     cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        #     cv2.putText(image, name[i], (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)
        # else:
        #     cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)
        #     cv2.putText(image, double_name[i], (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)

        bbox.append([x+w//2, y+h//2, w, h])

    # cv2.imshow('image', image)
    # cv2.waitKey(0)
    
    if plate_type == 'single':
        return bbox, name
    else:
        return bbox, double_name

# generate synthetic license plate
def generate_plate(plate_type):
    state = ["A", "B", "C", "D", "F", "J", "K", "M", "N", "P", "R", "T", "W", "V", "Q", "S", "Z"]
    alphabets = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", 
                "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
    first_num = ["1","2","3","4","5","6","7","8","9"]
    other_num = ["0","1","2","3","4","5","6","7","8","9"]

    font_type = ['ArialBold.ttf', 'BebasNeue.ttf', 'GrandJunction.ttf', 'HelveticaNowMicro.ttf', 'PaloCompressedMedium.ttf']

    # generate license plate number
    alphabets_group = random.choice(state)
    number_group = random.choice(first_num)

    alphabets_group = []
    for _ in range(3):
        alphabets_group += random.choice(alphabets)
    for _ in range(3):
        number_group += random.choice(other_num)

    alphabets_group = ''.join(alphabets_group)
    plate = alphabets_group + " " + number_group

    font = random.choice(font_type)
    margin = (mm2pix(25), mm2pix(25), mm2pix(25), mm2pix(25))

    if plate_type == 'single':
        # The generators use the same arguments as the CLI, only as parameters
        generator = GeneratorFromStrings(
            [plate],
            count=1,
            fonts=[f"{os.getcwd()}/font/{font}"],
            background_type=-1,
            image_dir=f'{os.getcwd()}/backplate/',
            text_color="#FFFFFF",
            alignment=0,
            margins=margin,
            size=mm2pix(90),
            fit=True
        )

        for img, lbl in generator:
            image = np.array(img)
            bbox, plate = getbbox(image, plate, font)

            # img.save(f"{os.getcwd()}/plate/{plate}.png","PNG")
    else:
        plate_txt = plate.split(' ')
        img_list = []
        margin = [margin, (0, mm2pix(10), mm2pix(10), mm2pix(10))]

        for i in range(2):
            # The generators use the same arguments as the CLI, only as parameters
            generator = GeneratorFromStrings(
                [plate_txt[i]],
                count=1,
                fonts=[f"{os.getcwd()}/font/{font}"],
                background_type=-1,
                image_dir=f'{os.getcwd()}/backplate/',
                text_color="#FFFFFF",
                alignment=0,
                margins=margin[i],
                size=mm2pix(90),
                fit=True
            )

            for img, lbl in generator:
                image = np.array(img)
                img_list.append(image)        

        pad = (img_list[1].shape[1] - img_list[0].shape[1])//2
        img_list[0] = cv2.copyMakeBorder(img_list[0], 0, 0, pad, pad ,cv2.BORDER_CONSTANT)
        if img_list[0].shape != img_list[1].shape:
            img_list[0] = cv2.resize(img_list[0], (img_list[1].shape[1], img_list[1].shape[0]))

        image = cv2.vconcat(img_list) 

        bbox, plate = getbbox(image, plate, font, 'double')

        # cv2.imwrite(f"{os.getcwd()}/plate/{plate}.png", im_v)
    
    return image, bbox, plate
