import os
from typing import List

import polars as pl
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

LABEL_COLS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]

class DinoV3Dataset(Dataset):
    def __init__(self, csv_path: str, image_dir: str, processor):
        df = pl.read_csv(csv_path)

        img_col = "Image_name"

        self.image_ids: List[str] = df[img_col].to_list()

        self.labels = df.select(LABEL_COLS).to_numpy().astype(np.float32)

        self.image_dir = image_dir
        self.processor = processor

    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_name = self.image_ids[idx]
        label_np = self.labels[idx]
        label = torch.from_numpy(label_np)

        img_path = os.path.join(self.image_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        processed = self.processor(images=image, return_tensors="pt")
        pixel_values = processed["pixel_values"].squeeze(0)

        return pixel_values, label
    
    def split_Dataset(csv_path: str, train_out: str, val_out: str, val_ratio, seed: int = 52):
        df = pl.read_csv(csv_path)

        df = df.sample(n=df.height, shuffle=True, seed=seed)

        n_val = int(df.height * val_ratio)
        val_df = df[:n_val]
        train_df = df[n_val:]

        train_df.write_csv(train_out)
        val_df.write_csv(val_out)
    