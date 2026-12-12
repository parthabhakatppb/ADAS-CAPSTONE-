"""
PyTorch Dataset for the merged IDD/KITTI/DAWN(/Waymo) dataset produced
by scripts/merge_datasets.py. Unlike BDD100KDataset, most sources here
don't have per-image weather/timeofday attributes (only DAWN does), so
weather/timeofday labels default to "unknown" unless the image came
from a source with that metadata — the WeatherHead loss just gets
skipped for those samples rather than fed a fabricated label.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from configs.unified_classes import NUM_UNIFIED_CLASSES

WEATHER_CLASSES = ["clear", "rainy", "foggy", "sandy", "snowy", "unknown"]


class UnifiedYoloDataset(Dataset):
    def __init__(self, merged_root, split="train", img_size=640, dawn_scene_csv=None):
        self.root = Path(merged_root)
        self.img_dir = self.root / "images" / split
        self.lbl_dir = self.root / "labels" / split
        self.img_size = img_size

        self.image_files = sorted(
            list(self.img_dir.glob("*.jpg"))
            + list(self.img_dir.glob("*.jpeg"))
            + list(self.img_dir.glob("*.png"))
            + list(self.img_dir.glob("*.ppm"))
        )

        self.weather_lookup = {}
        if dawn_scene_csv and Path(dawn_scene_csv).exists():
            df = pd.read_csv(dawn_scene_csv)
            for _, row in df.iterrows():
                # merged filenames are "dawn__<original_stem>.jpg"
                self.weather_lookup[f"dawn__{Path(row['image']).stem}"] = row["weather"]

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

        weather_name = self.weather_lookup.get(stem, "unknown")
        weather_id = WEATHER_CLASSES.index(weather_name) if weather_name in WEATHER_CLASSES else WEATHER_CLASSES.index("unknown")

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
            "weather_label": torch.tensor(weather_id, dtype=torch.long),
            "has_weather_label": weather_name != "unknown",
            "source": stem.split("__")[0],
            "file": img_path.name,
        }


def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch])
    weather = torch.stack([b["weather_label"] for b in batch])
    has_weather = torch.tensor([b["has_weather_label"] for b in batch])
    boxes = [b["boxes"] for b in batch]
    classes = [b["classes"] for b in batch]
    sources = [b["source"] for b in batch]
    files = [b["file"] for b in batch]
    return {
        "image": images, "boxes": boxes, "classes": classes,
        "weather_label": weather, "has_weather_label": has_weather,
        "source": sources, "file": files,
    }
