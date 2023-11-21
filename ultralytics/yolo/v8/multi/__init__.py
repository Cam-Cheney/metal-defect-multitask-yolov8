# Ultralytics YOLO 🚀, AGPL-3.0 license

from .predict import MultiPredictor, predict
from .train import MultiTrainer, train
from .val import MultiValidator, val

__all__ = 'MultiPredictor', 'predict', 'MultiTrainer', 'train', 'MultiValidator', 'val'
