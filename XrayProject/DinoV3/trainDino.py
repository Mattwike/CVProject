from torch.utils.data import DataLoader
from tqdm import tqdm
import polars as pl
import torch
import os
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import time
import matplotlib.pyplot as plt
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
    def __init__(self, patience: int=5, min_delta: float =0.0):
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

def get_curent_lr(optimizer):
    return float(optimizer.param_groups[0]['lr'])

def get_auc_roc(labels: np.ndarray, predictions: np.ndarray, label_names: list):
    per_label_auc = {}
    roc = {}
    aucs = []

    for i, name in enumerate(label_names):
        yt = labels[:, i]
        yp = predictions[:, i]

        if np.unique(yt).shape[0] < 2:
            per_label_auc[name] = 'N/A'
            continue
            
        auc = float(roc_auc_score(yt, yp))
        per_label_auc[name] = auc
        aucs.append(auc)

        fpr, tpr, _ = roc_curve(yt, yp)
        roc[name] = (fpr, tpr)

    mean_auc = np.mean(aucs) if len(aucs) > 0 else None
    return mean_auc, per_label_auc, roc

def plot_save_roc(roc_data, out_path: str, epoch: int):
    os.makedirs(out_path, exist_ok=True)

    plt.figure()
    for label, (fpr, tpr) in roc_data.items():
        plt.plot(fpr, tpr, label=label)
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves - Epoch {epoch}')
    plt.legend(fontsize=7, ncol=2)
    plt.savefig(os.path.join(out_path, f'roc_epoch_{epoch}.png'))
    plt.close()

    per_class_path = os.path.join(out_path, 'per_class')
    os.makedirs(per_class_path, exist_ok=True)
    for label, (fpr, tpr) in roc_data.items():
        plt.figure()
        plt.plot(fpr, tpr)
        plt.plot([0, 1], [0, 1], linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {label} - Epoch {epoch}')
        plt.legend()
        plt.savefig(os.path.join(per_class_path, f'roc_{label}_epoch_{epoch}.png'))
        plt.close()

def train_dino(model, dataloader: DataLoader, epoch: int, device: torch.device, optimizer, criterion):
    model.train()
    loss = 0.0
    n_batches = 0

    for batch_idx, (pixel_values, labels) in enumerate(dataloader):
        pixel_values = pixel_values.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(pixel_values)
        batch_loss = criterion(logits, labels)

        batch_loss.backward()
        optimizer.step()

        loss += batch_loss.item()
        n_batches += 1
        
    return loss / max(n_batches, 1)

def evaluate_dino(model, dataloader: DataLoader, device: torch.device, criterion, threshold: float = 0.5):
    model.eval()
    loss = 0.0
    n_batches = 0

    labels = []
    allProbs = []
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

        allProbs.append(probs.cpu())
        predictions.append(preds.cpu())
        labels.append(batchLabels.cpu())

    avg_loss = loss / max(n_batches, 1)

    probabilities = torch.cat(allProbs, dim=0).cpu().detach().numpy()
    predictions = torch.cat(predictions, dim=0)
    labels = torch.cat(labels, dim=0)
    correct = (predictions == labels).float()
    avgAcc = correct.mean().item()
    mean_auc, per_class_auc, roc_data = get_auc_roc(labels, probabilities, LABEL_COLS)

    return {
        "avg_loss": float(avg_loss),
        "mean_auc": mean_auc,
        "per_class_auc": per_class_auc,
        "roc_data": roc_data,
        "avg_accuracy": avgAcc
    }

def main():
    print("Starting DinoV3 Training")
    train_csv = "Dataset/CheXpert-v1.0-small/train.csv"
    val_csv = "Dataset/CheXpert-v1.0-small/valid.csv"
    image_dir = "Dataset"

    backbone_model = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    batch_size = 64
    num_epochs = 20
    lr = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    out_dir = "checkpoints"
    roc_dir = os.path.join(out_dir, "roc_curves")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(roc_dir, exist_ok=True)

    processor = AutoImageProcessor.from_pretrained(backbone_model)
    num_labels = len(LABEL_COLS)

    train_dataset = DinoV3Dataset(train_csv, image_dir, processor)
    val_dataset = DinoV3Dataset(val_csv, image_dir, processor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True, persistent_workers=True, prefetch_factor=4)

    model = DinoV3(num_classes=num_labels).to(device)

    pos_weight = compute_pos_weight(train_csv, image_col="Image_name").to(device)

    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_loss = float("inf")
    early_stopper = earlyStopping(patience=5, min_delta=0.0005)

    log_path = os.path.join("checkpoints", "metrics.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("epoch,train_loss_mean,val_loss_mean,lr,epoch_time_sec,mean_auc,"+ ",".join([f"auc_{c.replace(' ', '_')}" for c in LABEL_COLS]) + "\n")

    for epoch in range(num_epochs):
        t0 = time.perf_counter()
        print(f"Epoch {epoch+1}/{num_epochs}")
        train_loss = train_dino(model, train_loader, epoch, device, optimizer, criterion)
        val_metrics = evaluate_dino(model, val_loader, device, criterion)

        epoch_time = time.perf_counter() - t0
        curr_lr = get_curent_lr(optimizer)

        val_loss = val_metrics["avg_loss"]
        val_accuracy = val_metrics["avg_accuracy"]
        mean_auc = val_metrics["mean_auc"]
        per_class_auc = val_metrics["per_class_auc"]
        roc_data = val_metrics["roc_data"]

        plot_save_roc(roc_data, roc_dir, epoch + 1)
        scheduler.step(mean_auc)

        auc_vals = []

        for label in LABEL_COLS:
            auc = per_class_auc.get(label, 'N/A')
            if isinstance(auc, (float, np.floating)):
                auc_vals.append(f"{auc:.6f}")
            else:
                auc_vals.append('0.0')

        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_accuracy:.4f} - Mean AUC: {mean_auc:.4f} - LR: {curr_lr:.6f} - Time: {epoch_time:.1f}s")
        with open(log_path, "a") as f:
            f.write(f"{epoch+1},{train_loss:.6f},{val_loss:.6f},{curr_lr:.6f},{epoch_time:.1f},{mean_auc:.6f}," + ",".join(auc_vals) + "\n")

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