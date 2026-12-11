"""YOLOX-s on CARLA labels + forward distance per box.

Each box gets one extra output p. The forward distance is  z = exp(p) * fx / 100, where fx is the focal length
in pixels of the image the network sees. Dividing by fx keeps the output valid when the image is resized,
so mosaic / scale augmentation only has to rescale the label the same way. Left and up come from the box
centre and K (see perception/scripts/predict_xyz.py):  left = -(u - cx) * z / fx,  up = -(v - cy) * z / fy.

Label column 5 inside the pipeline = fx_px / z (focal length in current image pixels per metre of depth);
it scales with the image exactly like a box coordinate. Mixup is off (it blends two images, so depth is ambiguous).

    cd C:\\workspace2\\YOLOX
    python tools/train.py -f exps/fzi/yolox_s_carla_depth.py -d 1 -b 16 --fp16 -c weights/yolox_s.pth
"""

import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolox_s_carla import Exp as CarlaExp          # noqa: E402
from yolox_s_fzi import JsonlDataset                # noqa: E402

from yolox.data import MosaicDetection              # noqa: E402
from yolox.data.data_augment import _mirror, apply_affine_to_bboxes, augment_hsv, get_affine_matrix, preproc  # noqa
from yolox.data.datasets.datasets_wrapper import Dataset  # noqa: E402
from yolox.data.datasets.mosaicdetection import get_mosaic_coordinate  # noqa: E402
from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead  # noqa: E402
from yolox.utils import xyxy2cxcywh                 # noqa: E402

DEPTH_C = 100.0          # p = log(DEPTH_C * z / fx): roughly -3..2 for these images, a good range for a conv output


# ---------------------------------------------------------------- data
class DepthJsonlDataset(JsonlDataset):
    """Labels get a 6th column: fx / z, in pixels of the resized image."""

    def load_anno_from_ids(self, id_):
        res, img_info, resized_info, file_name = super().load_anno_from_ids(id_)
        im = self.coco.loadImgs(id_)[0]
        r = min(self.img_size[0] / im["height"], self.img_size[1] / im["width"])
        # the parent keeps the objects that got a "clean_bbox", in the same order as res
        objs = [a for a in self.coco.loadAnns(self.coco.getAnnIds(imgIds=[int(id_)], iscrowd=False))
                if "clean_bbox" in a]
        v = [im["fx"] * r / a["depth"] if im.get("fx") and a.get("depth", 0) > 0 else 0.0 for a in objs]
        res = np.hstack([res, np.array(v, dtype=res.dtype).reshape(-1, 1)])
        return res, img_info, resized_info, file_name


class DepthMosaic(MosaicDetection):
    """MosaicDetection (without mixup) that also rescales label column 5."""

    @Dataset.mosaic_getitem
    def __getitem__(self, idx):
        if not (self.enable_mosaic and random.random() < self.mosaic_prob):
            self._dataset._input_dim = self.input_dim
            img, label, img_info, img_id = self._dataset.pull_item(idx)
            img, label = self.preproc(img, label, self.input_dim)
            return img, label, img_info, img_id

        input_h, input_w = self._dataset.input_dim
        yc = int(random.uniform(0.5 * input_h, 1.5 * input_h))
        xc = int(random.uniform(0.5 * input_w, 1.5 * input_w))
        indices = [idx] + [random.randint(0, len(self._dataset) - 1) for _ in range(3)]
        mosaic_labels = []
        for i_mosaic, index in enumerate(indices):
            img, _labels, _, img_id = self._dataset.pull_item(index)
            h0, w0 = img.shape[:2]
            scale = min(input_h / h0, input_w / w0)
            img = cv2.resize(img, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_LINEAR)
            h, w, c = img.shape
            if i_mosaic == 0:
                mosaic_img = np.full((input_h * 2, input_w * 2, c), 114, dtype=np.uint8)
            (l_x1, l_y1, l_x2, l_y2), (s_x1, s_y1, s_x2, s_y2) = get_mosaic_coordinate(
                mosaic_img, i_mosaic, xc, yc, w, h, input_h, input_w)
            mosaic_img[l_y1:l_y2, l_x1:l_x2] = img[s_y1:s_y2, s_x1:s_x2]
            labels = _labels.copy()
            labels[:, [0, 2]] = scale * _labels[:, [0, 2]] + (l_x1 - s_x1)
            labels[:, [1, 3]] = scale * _labels[:, [1, 3]] + (l_y1 - s_y1)
            labels[:, 5] = scale * _labels[:, 5]
            mosaic_labels.append(labels)

        mosaic_labels = np.concatenate(mosaic_labels, 0)
        mosaic_labels[:, [0, 2]] = mosaic_labels[:, [0, 2]].clip(0, 2 * input_w)
        mosaic_labels[:, [1, 3]] = mosaic_labels[:, [1, 3]].clip(0, 2 * input_h)

        M, s = get_affine_matrix((input_w, input_h), self.degrees, self.translate, self.scale, self.shear)
        mosaic_img = cv2.warpAffine(mosaic_img, M, dsize=(input_w, input_h), borderValue=(114, 114, 114))
        if len(mosaic_labels):
            mosaic_labels = apply_affine_to_bboxes(mosaic_labels, (input_w, input_h), M, s)
            mosaic_labels[:, 5] *= s

        img, labels = self.preproc(mosaic_img, mosaic_labels, self.input_dim)
        return img, labels, (img.shape[1], img.shape[0]), img_id


class DepthTrainTransform:
    """TrainTransform that keeps column 5. Output rows: [class, cx, cy, w, h, fx/z]."""

    def __init__(self, max_labels=120, flip_prob=0.5, hsv_prob=1.0):
        self.max_labels, self.flip_prob, self.hsv_prob = max_labels, flip_prob, hsv_prob

    def __call__(self, image, targets, input_dim):
        out = np.zeros((self.max_labels, 6), dtype=np.float32)
        if len(targets) == 0:
            image, _ = preproc(image, input_dim)
            return image, out
        boxes, cls, v = targets[:, :4].copy(), targets[:, 4].copy(), targets[:, 5].copy()
        if random.random() < self.hsv_prob:
            augment_hsv(image)
        image, boxes = _mirror(image, boxes, self.flip_prob)      # flipping does not change depth
        image, r = preproc(image, input_dim)
        boxes = xyxy2cxcywh(boxes) * r
        keep = np.minimum(boxes[:, 2], boxes[:, 3]) > 1
        t = np.hstack([cls[keep, None], boxes[keep], v[keep, None] * r])[: self.max_labels]
        out[: len(t)] = t
        return image, out


# ---------------------------------------------------------------- model
class DepthHead(YOLOXHead):
    """YOLOXHead + one depth output per anchor (on the regression features).
    Output channels: [x, y, w, h, obj, classes..., depth]. Depth loss: L1 on p for the anchors SimOTA
    assigned to an object (the same ones that learn the box)."""

    def __init__(self, num_classes, width, in_channels, act, depth_weight=1.0):
        super().__init__(num_classes, width, in_channels=in_channels, act=act)
        self.depth_preds = nn.ModuleList(nn.Conv2d(int(256 * width), 1, 1) for _ in in_channels)
        self.depth_weight = depth_weight

    def forward(self, xin, labels=None, imgs=None):
        outputs, origin_preds, x_shifts, y_shifts, expanded_strides = [], [], [], [], []
        for k, (stride, x) in enumerate(zip(self.strides, xin)):
            x = self.stems[k](x)
            cls_output = self.cls_preds[k](self.cls_convs[k](x))
            reg_feat = self.reg_convs[k](x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)
            depth_output = self.depth_preds[k](reg_feat)
            if self.training:
                output, grid = self.get_output_and_grid(
                    torch.cat([reg_output, obj_output, cls_output, depth_output], 1), k, stride, xin[0].type())
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(torch.full((1, grid.shape[1]), stride).type_as(xin[0]))
                if self.use_l1:
                    b, _, hs, ws = reg_output.shape
                    origin_preds.append(reg_output.view(b, 1, 4, hs, ws).permute(0, 1, 3, 4, 2).reshape(b, -1, 4))
            else:
                output = torch.cat([reg_output, obj_output.sigmoid(), cls_output.sigmoid(), depth_output], 1)
            outputs.append(output)

        if self.training:
            return self.get_losses(imgs, x_shifts, y_shifts, expanded_strides, labels, torch.cat(outputs, 1),
                                   origin_preds, dtype=xin[0].dtype)
        self.hw = [x.shape[-2:] for x in outputs]
        outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)
        return self.decode_outputs(outputs, dtype=xin[0].type()) if self.decode_in_inference else outputs

    def get_output_and_grid(self, output, k, stride, dtype):
        # same as the parent; the parent's view() assumes 5 + num_classes channels, here there is one more
        b, n_ch, hs, ws = output.shape
        if self.grids[k].shape[2:4] != output.shape[2:4]:
            yv, xv = torch.meshgrid(torch.arange(hs), torch.arange(ws), indexing="ij")
            self.grids[k] = torch.stack((xv, yv), 2).view(1, 1, hs, ws, 2).type(dtype)
        output = output.view(b, 1, n_ch, hs, ws).permute(0, 1, 3, 4, 2).reshape(b, hs * ws, -1)
        grid = self.grids[k].view(1, -1, 2)
        output[..., :2] = (output[..., :2] + grid) * stride
        output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
        return output, grid

    def get_assignments(self, batch_idx, num_gt, *args, **kwargs):
        r = super().get_assignments(batch_idx, num_gt, *args, **kwargs)
        self._assigned.append((batch_idx, num_gt, r[1], r[3]))     # fg_mask, matched_gt_inds
        return r

    def get_losses(self, imgs, x_shifts, y_shifts, expanded_strides, labels, outputs, origin_preds, dtype):
        self._assigned = []
        loss, iou, obj, cls, l1, fg = super().get_losses(
            imgs, x_shifts, y_shifts, expanded_strides, labels[..., :5], outputs[..., :-1], origin_preds, dtype)
        preds, targets = [], []
        for b, n, fg_mask, inds in self._assigned:
            v = labels[b, :n, 5][inds]
            ok = v > 0                                                  # objects without a depth label
            preds.append(outputs[b, :, -1][fg_mask][ok])
            targets.append(torch.log(DEPTH_C / v[ok]))
        p = torch.cat(preds).float() if preds else outputs.new_zeros(0)
        loss_depth = (p - torch.cat(targets).float()).abs().mean() if p.numel() else outputs[..., -1].sum() * 0
        return loss + self.depth_weight * loss_depth, iou, obj, cls, l1, fg, loss_depth


class DepthYOLOX(YOLOX):
    def forward(self, x, targets=None):
        fpn_outs = self.backbone(x)
        if not self.training:
            return self.head(fpn_outs)
        loss, iou, conf, cls, l1, num_fg, depth = self.head(fpn_outs, targets, x)
        return {"total_loss": loss, "iou_loss": iou, "l1_loss": l1, "conf_loss": conf, "cls_loss": cls,
                "depth_loss": depth, "num_fg": num_fg}


# ---------------------------------------------------------------- exp
class Exp(CarlaExp):
    def __init__(self):
        super().__init__()
        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]
        self.enable_mixup = False
        self.depth_weight = 1.0

    def _dataset(self, split, img_size, preproc):
        return DepthJsonlDataset(os.path.join(self.label_dir, f"{split}.jsonl"), self.classes, img_size, preproc,
                                 name=split, exclude_cameras=self.exclude_cameras, frame_step=self.frame_step)

    def get_model(self):
        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels, act=self.act)
            head = DepthHead(self.num_classes, self.width, in_channels, self.act, self.depth_weight)
            self.model = DepthYOLOX(backbone, head)
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03
        self.model.head.initialize_biases(1e-2)
        self.model.train()
        return self.model

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img=None):
        # same as the base class, with DepthMosaic / DepthTrainTransform
        from yolox.data import DataLoader, InfiniteSampler, YoloBatchSampler, worker_init_reset_seed
        if self.dataset is None:
            self.dataset = self.get_dataset()
        self.dataset = DepthMosaic(
            dataset=self.dataset, mosaic=not no_aug, img_size=self.input_size,
            preproc=DepthTrainTransform(self.max_labels, self.flip_prob, self.hsv_prob),
            degrees=self.degrees, translate=self.translate, mosaic_scale=self.mosaic_scale,
            shear=self.shear, enable_mixup=False, mosaic_prob=self.mosaic_prob)
        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)
        batch_sampler = YoloBatchSampler(sampler=sampler, batch_size=batch_size, drop_last=False, mosaic=not no_aug)
        return DataLoader(self.dataset, num_workers=self.data_num_workers, pin_memory=True,
                          batch_sampler=batch_sampler, worker_init_fn=worker_init_reset_seed)
