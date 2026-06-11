import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CamVidDataset
from model_unet import UNet
from utils import (
    compute_confusion_matrix,
    compute_metrics,
    ensure_dir,
    get_device,
    load_config,
    save_json,
    save_training_curves,
    set_seed,
)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for batch in tqdm(loader, desc="Train", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes):
    model.eval()
    running_loss = 0.0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for batch in tqdm(loader, desc="Val", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)
        loss = criterion(logits, masks)
        preds = torch.argmax(logits, dim=1)

        running_loss += loss.item() * images.size(0)
        confusion += compute_confusion_matrix(
            preds.cpu().numpy(),
            masks.cpu().numpy(),
            num_classes,
        )

    metrics = compute_metrics(confusion)
    return running_loss / len(loader.dataset), metrics


def append_log(log_path, row, write_header=False):
    ensure_dir(Path(log_path).parent)
    with open(log_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/camvid_unet.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["train"]["seed"])
    device = get_device()
    print(f"Using device: {device}")

    class_dict_path = Path(config["data"]["root_dir"]) / "class_dict.csv"
    train_dataset = CamVidDataset(
        root_dir=config["data"]["root_dir"],
        split="train",
        image_size=config["data"]["image_size"],
        class_dict_path=class_dict_path,
        augment=True,
    )
    val_dataset = CamVidDataset(
        root_dir=config["data"]["root_dir"],
        split="val",
        image_size=config["data"]["image_size"],
        class_dict_path=class_dict_path,
        augment=False,
    )

    num_classes = len(train_dataset.class_names)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["train"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    model = UNet(
        in_channels=3,
        num_classes=num_classes,
        base_channels=config["model"]["base_channels"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )

    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    ensure_dir(checkpoint_dir)
    log_path = Path(config["paths"]["log_dir"]) / "train_log.csv"
    if log_path.exists():
        log_path.unlink()

    history = {"train_loss": [], "val_loss": [], "val_miou": []}
    best_miou = -1.0

    for epoch in range(1, config["train"]["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics = validate(model, val_loader, criterion, device, num_classes)
        val_miou = val_metrics["mean_iou"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_miou"].append(val_miou)

        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "val_loss": f"{val_loss:.6f}",
            "val_pixel_accuracy": f"{val_metrics['pixel_accuracy']:.6f}",
            "val_mean_iou": f"{val_miou:.6f}",
        }
        append_log(log_path, row, write_header=(epoch == 1))

        print(
            f"Epoch [{epoch}/{config['train']['epochs']}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_PA={val_metrics['pixel_accuracy']:.4f} val_mIoU={val_miou:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "num_classes": num_classes,
            "class_names": train_dataset.class_names,
            "colors": train_dataset.colors,
            "config": config,
            "metrics": val_metrics,
        }
        torch.save(checkpoint, checkpoint_dir / "last_unet.pth")

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(checkpoint, checkpoint_dir / "best_unet.pth")
            print(f"Saved best checkpoint with val mIoU={best_miou:.4f}")

    save_training_curves(history, Path(config["paths"]["figure_dir"]) / "training_curves.png")
    save_json(history, Path(config["paths"]["log_dir"]) / "history.json")
    print("Training finished.")


if __name__ == "__main__":
    main()
