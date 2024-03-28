# Generate synthetic license plate dataset from roboflow dataset format.

# ├─dataset root
# │ ├─data.yaml
# │ ├─test
# │ │ ├─images
# │ │ ├─labels
# │ ├─train
# │ │ ├─images
# │ │ ├─labels
# │ ├─valid
# │ │ ├─images
# │ │ ├─labels

import os
import cv2
import argparse
from utils.replace_image import skew_replace


# obtain labels dict, LP cls and final OCR cls
def read_yaml(yaml_path):
    ocr_label = 0
    lp_cls = 0

    with open(yaml_path, 'r') as f:
        data = f.readlines()

    # create license plate labels as a dictionary
    # ie. {'0': 0, '1': 1, '2': 2, ...}  
    labels = {}

    for item in data:
        if item.startswith('names:'):
            names = item.lstrip('names: [').rstrip(']\n')
            names = names.split(',')
            for count, name in enumerate(names):
                name = name.replace("'", "").strip()
                labels[name] = count

                if name == 'licensePlate':
                    lp_cls = count
                if len(name) == 1:
                    ocr_label = count

            return labels, lp_cls, ocr_label


def main():
    # parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_dir', type=str, help='input directory', required=True)
    parser.add_argument('-n', '--num', type=int, default=1, help='number of synthetic image per input image')
    opt = parser.parse_args()

    # count failed images
    failed = []

    # define input directory
    input_dir = opt.input_dir
    output_dir = input_dir.rstrip('/') + '_synthetic/'

    # create folder
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    # obtain LP cls and final OCR cls
    labels, lp_cls, ocr_label = read_yaml(opt.input_dir+'data.yaml')

    # loop between train, test, valid
    files = [file for file in os.listdir(input_dir) if '.' not in file]
    for item in files:
        print(f'{item.capitalize()} images')
        label_path = input_dir + item + '/labels/'
        image_path = input_dir + item + '/images/'

        new_label_path = output_dir + item + '/labels/'
        new_image_path = output_dir + item + '/images/'

        # create train, test, valid folder
        if not os.path.exists(new_image_path):
            os.mkdir(output_dir+item)
            os.mkdir(new_label_path)
            os.mkdir(new_image_path)

        images = os.listdir(image_path)
        for count, file in enumerate(images):
            print(f'=== {count+1}/{len(images)} images ===')
            name = '.'.join(file.split('.')[:-1])

            # obtain license plate coordinates
            plate_bboxes = []
            with open(label_path+name+'.txt', 'r') as f:
                data = f.readlines()
                for i in range(len(data)):
                    if data[i][:2] == str(lp_cls):
                        plate_bboxes.append(data[i])
                        plate_bboxes[-1] = plate_bboxes[-1].strip()
                        plate_bboxes[-1] = plate_bboxes[-1].split(' ')[1:]
                        plate_bboxes[-1] = [float(coordinate) for coordinate in plate_bboxes[-1]]

            # replace license plates
            try:
                for n in range(opt.num):
                    img = cv2.imread(image_path+file)
                    img_h, img_w, _ = img.shape

                    all_bboxes = []
                    for xn, yn, wn, hn in plate_bboxes:
                        x, y, w, h = xn*img_w, yn*img_h, wn*img_w, hn*img_h

                        if h/w > 0.75:
                            plate_type = 'double'
                        else:
                            plate_type = 'single'
    
                        x1, y1, x2, y2 = int(x-w/2), int(y-h/2), int(x+w/2), int(y+h/2)

                        crop_img = img[y1:y2, x1:x2]
                        replaced_img, resized_bboxes, plate_number = skew_replace(crop_img, plate_type)
                        img[y1:y2, x1:x2] = replaced_img

                        for i in range(len(resized_bboxes)):
                            x, y, w, h = resized_bboxes[i]
                            new_x = x + x1
                            new_y = y + y1
                            resized_bboxes[i] = [new_x, new_y, w, h]

                        all_bboxes.append([resized_bboxes, plate_number])

                    # save image and labels
                    cv2.imwrite(new_image_path+name+f'_{n}'+'.jpg', img)

                    with open(new_label_path+name+f'_{n}'+'.txt', 'w') as f:
                        for license_plate in all_bboxes:
                            bboxes, plate = license_plate
                            for idx, bbox in enumerate(bboxes):
                                x, y, w, h = bbox
                                xn, yn, wn, hn = str(x/img_w), str(y/img_h), str(w/img_w), str(h/img_h)
                                str_bbox = [xn, yn, wn, hn]

                                joined_bbox = ' '.join(str_bbox)
                                label = str(labels[plate[idx]])
                                f.write(label+' '+joined_bbox+'\n')

                        # add bounding boxes for classes other than alphanumeric characters
                        for txt in data:
                            if isinstance(txt, str):
                                if int(txt[:2]) > ocr_label:
                                    f.write(txt)
                            else:
                                f.write(' '.join(txt)+'\n')
            except TypeError:
                failed.append(item+'/'+file)
            
        #     break
        # break

    # replace roman numerals with text and create new data.yaml
    num2word = {'0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
                '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine'}
    new_labels = {}
    for key, value in labels.items():
        if key.isdigit():
            new_labels[num2word[key]] = value
        else:
            new_labels[key] = value

    # create a new data.yaml
    with open(output_dir+'data.yaml', 'w') as f:
        f.write(f'nc: {len(new_labels)}\n')
        f.write('names: [')
        keys = [f"'{key}'" for key in new_labels.keys()]
        f.write(f"{', '.join(keys)}")
        f.write(']')

    # Logging
    if len(failed) > 0:
        print(f'A total of {len(failed)} images failed to be replaced.')
    else:
        print('All images successfully generated.')

if __name__ == "__main__":
    main()
