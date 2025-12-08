from torch.utils.data import DataLoader
from tqdm import tqdm
import polars as pl
import torch
import os
import numpy as np
from transformers import AutoImageProcessor, DINOv3ConvNextModel
from CreateDinoDataset import DinoV3Dataset
from createDino import DinoV3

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

class earlyStopping:
    def __init__(self, patience: int =5, min_delta: float =0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def step(self, val_loss: float):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

def compute_pos_weight(csv_path: str, image_col: str = "Image_name"):
    df = pl.read_csv(csv_path)

    labels_df = df.select(LABEL_COLS)
    N = float(df.height)

    pos_count = labels_df.sum().to_numpy().astype(np.float32).ravel()
    neg_count = N - pos_count

    pos_counts = pos_count.astype(float)
    neg_counts = neg_count.astype(float)

    eps = 1e-6

    pos_weight = neg_counts / (pos_counts + eps)
    return torch.tensor(pos_weight, dtype=torch.float32)

def train_dino(model, dataloader: DataLoader, epoch: int, device: torch.device, optimizer, criterion):
    model.train()
    loss = 0.0
    n_batches = 0

    for batch_idx, (pixel_values, labels) in enumerate(dataloader):
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(pixel_values)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        loss += loss.item()
        n_batches += 1

        print(f"Epoch {epoch} | " f"Batch {batch_idx+1}/{len(dataloader)} | " f"Batch Loss: {loss.item():.4f}")


    return loss / max(n_batches, 1)

def evaluate_dino(model, dataloader: DataLoader, device: torch.device, criterion, threshold: float = 0.5):
    model.eval()
    loss = 0.0
    n_batches = 0

    labels = []
    predictions = []

    for pixel_values, batchLabels in dataloader:
        pixel_values = pixel_values.to(device)
        batchLabels = batchLabels.to(device)

        logits = model(pixel_values)
        batch_loss = criterion(logits, batchLabels)

        loss += batch_loss.item()
        n_batches += 1
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()

        predictions.append(preds.cpu())
        labels.append(batchLabels.cpu())

    avg_loss = loss / max(n_batches, 1)

    predictions = torch.cat(predictions, dim=0)
    labels = torch.cat(labels, dim=0)
    correct = (predictions == labels).float()
    avgAcc = correct.mean().item()

    return {"avg_loss": avg_loss, "avg_accuracy": avgAcc}

def main():
    print("Starting DinoV3 Training")
    train_csv = "Dataset/xray_slam/train_split.csv"
    val_csv = "Dataset/xray_slam/val_split.csv"
    image_dir = "Dataset/xray_slam/train1"

    backbone_model = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    batch_size = 64
    num_epochs = 20
    lr = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = AutoImageProcessor.from_pretrained(backbone_model)

    df_train = pl.read_csv(train_csv)
    label_cols = df_train.select(LABEL_COLS)
    num_labels = len(LABEL_COLS)

    train_dataset = DinoV3Dataset(train_csv, image_dir, processor)
    val_dataset = DinoV3Dataset(val_csv, image_dir, processor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = DinoV3(num_classes=num_labels).to(device)

    pos_weight = compute_pos_weight(train_csv, image_col="Image_name").to(device)

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")

    early_stopper = earlyStopping(patience=5, min_delta=0.0005)

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        train_loss = train_dino(model, train_loader, epoch, device, optimizer, criterion)
        val_metrics = evaluate_dino(model, val_loader, device, criterion)

        val_loss = val_metrics["avg_loss"]
        val_accuracy = val_metrics["avg_accuracy"]

        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_accuracy:.4f}")
        early_stopper.step(val_loss)

        if early_stopper.early_stop:
            print("Early stopping triggered.")
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs("checkpoints", exist_ok=True)
            ckpt_path = os.path.join("checkpoints", f'best_model_epoch_{epoch}.pt')
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved best model checkpoint to {ckpt_path}")

if __name__ == "__main__":
    main()