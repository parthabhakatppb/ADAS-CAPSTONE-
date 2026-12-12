"""
Phase 1 dataset: images + boxes only, no drivable-area/weather heads
(those are Phase 2). Reads the merged KITTI+GTSDB set from
scripts/merge_phase1.py.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class Phase1Dataset(Dataset):
    def __init__(self, merged_root, split="train", img_size=640):
        self.root = Path(merged_root)
        self.img_dir = self.root / "images" / split
        self.lbl_dir = self.root / "labels" / split
        self.img_size = img_size
        self.image_files = sorted(
            list(self.img_dir.glob("*.png"))
            + list(self.img_dir.glob("*.ppm"))
            + list(self.img_dir.glob("*.jpg"))
            + list(self.img_dir.glob("*.jpeg"))
        )

    def __len__(self):
        return len(self.image_files)

    def _load_boxes(self, stem):
        txt = self.lbl_dir / f"{stem}.txt"
        boxes, classes = [], []
        if txt.exists() and txt.stat().st_size > 0:
            for line in txt.read_text().strip().splitlines():
                c, cx, cy, w, h = map(float, line.split())
                boxes.append([cx, cy, w, h])
                classes.append(int(c))
        return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int64)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        stem = img_path.stem
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        boxes_norm, classes = self._load_boxes(stem)
        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        if len(boxes_norm):
            cx, cy, bw, bh = boxes_norm[:, 0], boxes_norm[:, 1], boxes_norm[:, 2], boxes_norm[:, 3]
            x1 = (cx - bw / 2) * self.img_size
            y1 = (cy - bh / 2) * self.img_size
            x2 = (cx + bw / 2) * self.img_size
            y2 = (cy + bh / 2) * self.img_size
            boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
        else:
            boxes_xyxy = np.zeros((0, 4), dtype=np.float32)

        return {
            "image": img_t,
            "boxes": torch.from_numpy(boxes_xyxy),
            "classes": torch.from_numpy(classes),
            "file": img_path.name,
        }


def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch])
    boxes = [b["boxes"] for b in batch]
    classes = [b["classes"] for b in batch]
    files = [b["file"] for b in batch]
    return {"image": images, "boxes": boxes, "classes": classes, "file": files}
