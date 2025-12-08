import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformers import AutoImageProcessor, DINOv3ConvNextModel

csv_path = "Dataset/xray_slam/train1.csv"
image_dir = "Dataset/xray_slam/train1"

model = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"

image_processor = AutoImageProcessor.from_pretrained(model)

class DinoV3(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()

        self.backbone = DINOv3ConvNextModel.from_pretrained(model)

        for p in self.backbone.parameters():
            p.requires_grad = False

        hidden_size = self.backbone.config.hidden_sizes[-1]
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes)
        )
    
    def forward(self, x):
        outputs = self.backbone(pixel_values=x)
        features = outputs.pooler_output
        logits = self.classifier(features)
        return logits