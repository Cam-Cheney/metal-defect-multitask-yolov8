import sys, os
sys.path.insert(0, os.path.dirname(os.getcwd()))

from ultralytics import YOLO

if __name__ == '__main__':
    models = {'A': 'runs/detect/80epochs_OCR/weights/best.pt',
              'B': 'runs/detect/80epochs_LP/weights/best.pt',
              'C': 'runs/detect/80epochs_VCR/weights/best.pt',
              'D': 'runs/detect/80epochs_synthetic_960_5set_resume/weights/best.pt',
              'E3': 'runs/multi/40epochs_synthetic_960_5set_resume20_631/weights/best.pt'}

    for name, model in models.items():
        print(f'Model {name}')
        YOLO(model).info()
