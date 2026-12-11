"""YOLOX-s on fzi-aura labels (2D only: category + box).

Reads the .jsonl files made by perception/scripts/make_labels.py directly
(no format conversion, no image copies). yolox_s_carla.py reuses this file.

    cd C:\\workspace2\\YOLOX
    python tools/train.py -f exps/fzi/yolox_s_fzi.py -d 1 -b 16 --fp16 -c weights/yolox_s.pth
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
from pycocotools.coco import COCO

from yolox.data import COCODataset
from yolox.data.datasets.datasets_wrapper import CacheDataset
from yolox.exp import Exp as MyExp

WORKSPACE = Path(__file__).resolve().parents[3]                  # C:\workspace2


def read_labels(path, classes, exclude_cameras=(), frame_step=1):
    """jsonl -> in-memory COCO dict. Categories get ids 1..N in the order of `classes`.
    frame_step keeps every n-th image of each image folder (= one camera of one scene)."""
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    images, anns, seen = [], [], defaultdict(int)
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            img = Path(r["image"])
            if img.parent.name in exclude_cameras:
                continue
            k = seen[img.parent]
            seen[img.parent] += 1
            if k % frame_step:
                continue
            iid = len(images) + 1
            images.append({"id": iid, "file_name": str(img), "width": r["width"], "height": r["height"],
                           "fx": r.get("K", [0])[0]})          # focal length in pixels (used by the depth exp)
            for o in r["objects"]:
                if o["category"] not in cat_id:
                    continue
                x1, y1, x2, y2 = o["bbox_2d"]
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": cat_id[o["category"]],
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                             "depth": o["xyz"][0]})          # forward distance in metres
    return {"images": images, "annotations": anns,
            "categories": [{"id": i, "name": c} for c, i in cat_id.items()]}


class JsonlDataset(COCODataset):
    """COCODataset whose annotations come from a .jsonl label file instead of a COCO json file."""

    def __init__(self, label_file, classes, img_size, preproc=None, name="data", exclude_cameras=(), frame_step=1):
        self.coco = COCO()
        self.coco.dataset = read_labels(label_file, classes, exclude_cameras, frame_step)
        self.coco.createIndex()
        self.data_dir, self.json_file, self.name = str(Path(label_file).parent), str(label_file), name
        self.ids = self.coco.getImgIds()
        self.num_imgs = len(self.ids)
        self.class_ids = sorted(self.coco.getCatIds())
        self.cats = self.coco.loadCats(self.class_ids)
        self._classes = tuple(c["name"] for c in self.cats)
        self.img_size, self.preproc = img_size, preproc
        self.annotations = self._load_coco_annotations()
        CacheDataset.__init__(self, input_dimension=img_size, num_imgs=self.num_imgs, data_dir=self.data_dir,
                              cache_dir_name=f"cache_{name}", path_filename=[a[3] for a in self.annotations],
                              cache=False)

    def load_image(self, index):
        path = self.annotations[index][3]               # absolute path from the label file
        img = cv2.imread(path)
        assert img is not None, f"cannot read {path}"
        return img


class Exp(MyExp):
    def __init__(self):
        super().__init__()
        self.depth, self.width = 0.33, 0.50              # YOLOX-s
        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]

        # ---- data (change these) ----
        self.label_dir = WORKSPACE / "data" / "labels" / "fzi-aura"
        # fzi-aura's own categories. Delete entries to train fewer classes (others are then ignored).
        self.classes = [
            "car", "truck", "bus", "trailer", "caravan", "on rails",
            "person", "bicycle", "bicyclist", "motorcycle", "motorcyclist", "rider",
            "dynamic", "portable", "portable-rider",
        ]
        self.exclude_cameras = {"front_wide", "rear_wide"}   # lens distortion not in the calibration
        self.frame_step = 4                                  # every 4th frame per camera (neighbours look alike)

        self.num_classes = len(self.classes)
        self.input_size = (608, 960)                     # (h, w); fzi-aura images are 1.6:1
        self.test_size = (608, 960)
        self.multiscale_range = 3
        self.max_labels = 120                            # busy scenes have many objects

        self.max_epoch = 30
        self.no_aug_epochs = 5
        self.warmup_epochs = 1
        self.eval_interval = 5
        self.data_num_workers = 8
        self.save_history_ckpt = False                   # keep only best/latest, not one ~70 MB file per epoch

    def _dataset(self, split, img_size, preproc):
        return JsonlDataset(Path(self.label_dir) / f"{split}.jsonl", self.classes, img_size, preproc, name=split,
                            exclude_cameras=self.exclude_cameras, frame_step=self.frame_step)

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        from yolox.data import TrainTransform
        return self._dataset("train", self.input_size,
                             TrainTransform(max_labels=self.max_labels, flip_prob=self.flip_prob,
                                            hsv_prob=self.hsv_prob))

    def get_eval_dataset(self, **kwargs):
        from yolox.data import ValTransform
        split = "test" if kwargs.get("testdev", False) else "val"
        return self._dataset(split, self.test_size, ValTransform(legacy=kwargs.get("legacy", False)))

    def get_evaluator(self, batch_size, is_distributed, testdev=False, legacy=False):
        # same as the base class, but testdev=False always: our test split has labels, evaluate it normally
        import yolox.layers
        from yolox.evaluators import COCOEvaluator
        # YOLOX's fast evaluator compiles C++ on first use (needs ninja + a C++ compiler, which fails on
        # this machine). Hiding it makes YOLOX fall back to the standard pycocotools COCOeval.
        yolox.layers.__dict__.pop("COCOeval_opt", None)
        return COCOEvaluator(dataloader=self.get_eval_loader(batch_size, is_distributed, testdev=testdev,
                                                             legacy=legacy),
                             img_size=self.test_size, confthre=self.test_conf, nmsthre=self.nmsthre,
                             num_classes=self.num_classes, testdev=False)
