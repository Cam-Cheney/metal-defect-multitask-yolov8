# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch

from ultralytics.yolo.engine.predictor import BasePredictor
from ultralytics.yolo.engine.results import Results
from ultralytics.yolo.utils import DEFAULT_CFG, ROOT, ops


# edited
def split_dict(data, lengths):
    split_dicts = []

    current_index = 0
    for length in lengths:
        split_dict = {}
        count = 0
        for key, value in data.items():
            if key == (current_index + length):
                break
            if key >= current_index:
                split_dict[count] = value
                count += 1
        split_dicts.append(split_dict)
        current_index += length

    return split_dicts


class MultiPredictor(BasePredictor): # edited

    def postprocess(self, preds, img, orig_imgs):
        """Postprocesses predictions and returns a list of Results objects."""
        preds = ops.non_max_suppression(preds,
                                        self.args.conf,
                                        self.args.iou,
                                        agnostic=self.args.agnostic_nms,
                                        max_det=self.args.max_det,
                                        classes=self.args.classes)

        self.args.data = 'datasets/multi.yaml' if self.args.data is None else self.args.data # edited

        results = []
        for i, pred in enumerate(preds):
            orig_img = orig_imgs[i] if isinstance(orig_imgs, list) else orig_imgs
            if not isinstance(orig_imgs, torch.Tensor):
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
            path = self.batch[0]
            img_path = path[i] if isinstance(path, list) else path
            
            # edited
            with open(self.args.data, 'r') as f:
                data = f.readlines()
                for item in data:
                    if item.startswith('nc_list'):
                        item = item.lstrip('nc_list: [').rstrip(']\n').split(',')
                        nc_list = [int(nc) for nc in item]
                        break
            
            split_dicts = split_dict(self.model.names, nc_list)

            results.append(Results(orig_img=orig_img, path=img_path, names=split_dicts, boxes=pred))
        return results


def predict(cfg=DEFAULT_CFG, use_python=False):
    """Runs YOLO model inference on input image(s)."""
    model = cfg.model or 'yolov8-multi.pt'
    source = cfg.source if cfg.source is not None else ROOT / 'assets' if (ROOT / 'assets').exists() \
        else 'https://ultralytics.com/images/bus.jpg'

    args = dict(model=model, source=source)
    if use_python:
        from ultralytics import YOLO
        YOLO(model)(**args)
    else:
        predictor = MultiPredictor(overrides=args)
        predictor.predict_cli()


if __name__ == '__main__':
    predict()
