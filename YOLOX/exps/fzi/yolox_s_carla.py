"""YOLOX-s on CARLA labels only (made by perception/scripts/carla_labels.py).

    cd C:\\workspace2\\YOLOX
    python tools/train.py -f exps/fzi/yolox_s_carla.py -d 1 -b 16 --fp16 -c weights/yolox_s.pth
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolox_s_fzi import WORKSPACE, Exp as FziExp   # noqa: E402  (reuses the jsonl dataset code)


class Exp(FziExp):
    def __init__(self):
        super().__init__()
        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]

        self.label_dir = WORKSPACE / "data" / "labels" / "carla"
        self.classes = ["car", "truck", "bus", "bicycle", "motorcycle", "person"]
        self.exclude_cameras = set()
        self.frame_step = 1                              # CARLA frames are already 0.5 s apart

        self.num_classes = len(self.classes)
        self.input_size = (576, 1024)                    # CARLA images are ~16:9
        self.test_size = (576, 1024)

        # ~2,900 training images (~180 iterations per epoch at batch 16)
        self.max_epoch = 50
        self.no_aug_epochs = 10
        self.warmup_epochs = 3
        self.eval_interval = 5
