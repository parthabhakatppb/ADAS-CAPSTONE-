"""
PyTorch Dataset for the converted BDD100K data (after running
scripts/bdd_to_yolo.py). Returns image + YOLO-format boxes + drivable
mask + weather/timeofday labels in one item, so a single dataloader
feeds all three heads.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

WEATHER_CLASSES = ["clear", "rainy", "foggy", "other"]  # collapse snowy/overcast/partly cloudy -> "other" or extend as needed
TIMEOFDAY_CLASSES = ["daytime", "night", "dawn/dusk"]


def _map_weather(w):
    return w if w in WEATHER_CLASSES else "other"


def _map_timeofday(t):
    return t if t in TIMEOFDAY_CLASSES else "daytime"


class BDD100KDataset(Dataset):
    def __init__(self, images_dir, labels_dir, scene_csv, img_size=640,
                 drivable_masks_dir=None, augment=None):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.img_size = img_size
        self.drivable_masks_dir = Path(drivable_masks_dir) if drivable_masks_dir else None
        self.augment = augment

        self.image_files = sorted(self.images_dir.glob("*.jpg"))
        scene_df = pd.read_csv(scene_csv).set_index("image")
        self.scene_lookup = scene_df.to_dict("index")

    def __len__(self):
        return len(self.image_files)

    def _load_boxes(self, stem):
        txt = self.labels_dir / f"{stem}.txt"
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
        h0, w0 = img.shape[:2]
        img = cv2.resize(img, (self.img_size, self.img_size))

        boxes_norm, classes = self._load_boxes(stem)  # already normalized cx,cy,w,h

        drivable = np.zeros((self.img_size, self.img_size), dtype=np.int64)
        if self.drivable_masks_dir is not None:
            mask_path = self.drivable_masks_dir / f"{stem}.png"
            if mask_path.exists():
                m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                drivable = cv2.resize(m, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        scene = self.scene_lookup.get(img_path.name, {})
        weather_id = WEATHER_CLASSES.index(_map_weather(scene.get("weather", "other")))
        time_id = TIMEOFDAY_CLASSES.index(_map_timeofday(scene.get("timeofday", "daytime")))

        if self.augment is not None:
            transformed = self.augment(image=img, bboxes=boxes_norm, class_labels=classes, mask=drivable)
            img = transformed["image"]
            boxes_norm = np.array(transformed["bboxes"], dtype=np.float32) if transformed["bboxes"] else boxes_norm
            drivable = transformed["mask"]

        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        # convert normalized cx,cy,w,h -> pixel xyxy for loss matching against DetectionHead's boxes output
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
            "drivable_mask": torch.from_numpy(drivable).long(),
            "weather_label": torch.tensor(weather_id, dtype=torch.long),
            "timeofday_label": torch.tensor(time_id, dtype=torch.long),
            "orig_size": (h0, w0),
            "file": img_path.name,
        }


def collate_fn(batch):
    """Variable number of boxes per image -> keep boxes/classes as a list,
    stack everything else."""
    images = torch.stack([b["image"] for b in batch])
    drivable = torch.stack([b["drivable_mask"] for b in batch])
    weather = torch.stack([b["weather_label"] for b in batch])
    timeofday = torch.stack([b["timeofday_label"] for b in batch])
    boxes = [b["boxes"] for b in batch]
    classes = [b["classes"] for b in batch]
    files = [b["file"] for b in batch]
    return {
        "image": images, "boxes": boxes, "classes": classes,
        "drivable_mask": drivable, "weather_label": weather,
        "timeofday_label": timeofday, "file": files,
    }
