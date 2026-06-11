import csv
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_class_dict(csv_path):
    class_names = []
    colors = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("name") or row.get("class") or row.get("Class")
            r = row.get("r") or row.get("R")
            g = row.get("g") or row.get("G")
            b = row.get("b") or row.get("B")
            if name is None or r is None or g is None or b is None:
                raise ValueError(
                    "class_dict.csv must contain columns: name,r,g,b "
                    "(case-insensitive for RGB columns)."
                )
            class_names.append(str(name))
            colors.append((int(r), int(g), int(b)))

    if not class_names:
        raise ValueError(f"No classes found in {csv_path}")

    return class_names, colors


def mask_to_color(mask, colors):
    mask = np.asarray(mask, dtype=np.int64)
    color_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in enumerate(colors):
        color_mask[mask == class_id] = color
    return color_mask


def color_to_mask(mask_image, colors):
    mask_rgb = np.asarray(mask_image.convert("RGB"), dtype=np.uint8)
    label_mask = np.zeros(mask_rgb.shape[:2], dtype=np.int64)

    for class_id, color in enumerate(colors):
        matches = np.all(mask_rgb == np.array(color, dtype=np.uint8), axis=-1)
        label_mask[matches] = class_id

    return label_mask


def compute_confusion_matrix(pred, target, num_classes, ignore_index=None):
    pred = pred.reshape(-1).astype(np.int64)
    target = target.reshape(-1).astype(np.int64)

    valid = (target >= 0) & (target < num_classes)
    if ignore_index is not None:
        valid &= target != ignore_index

    hist = np.bincount(
        num_classes * target[valid] + pred[valid],
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    return hist


def compute_metrics(confusion_matrix):
    eps = 1e-10
    correct = np.diag(confusion_matrix).sum()
    total = confusion_matrix.sum()
    pixel_acc = correct / (total + eps)

    intersection = np.diag(confusion_matrix)
    union = (
        confusion_matrix.sum(axis=1)
        + confusion_matrix.sum(axis=0)
        - intersection
    )
    iou = intersection / (union + eps)
    iou[union == 0] = np.nan
    mean_iou = np.nanmean(iou)

    return {
        "pixel_accuracy": float(pixel_acc),
        "mean_iou": float(mean_iou),
        "class_iou": iou.tolist(),
    }


def save_json(data, path):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_training_curves(history, save_path):
    ensure_dir(Path(save_path).parent)
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["val_miou"], label="Val mIoU", color="tab:green")
    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title("Validation mIoU")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_prediction_figure(image, true_mask, pred_mask, colors, save_path, title=None):
    ensure_dir(Path(save_path).parent)

    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = np.clip(image * std + mean, 0, 1)
    elif isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))

    true_color = mask_to_color(true_mask, colors)
    pred_color = mask_to_color(pred_mask, colors)

    plt.figure(figsize=(12, 4))
    for idx, (item, name) in enumerate(
        [(image, "Image"), (true_color, "Ground Truth"), (pred_color, "Prediction")]
    ):
        plt.subplot(1, 3, idx + 1)
        plt.imshow(item)
        plt.title(name)
        plt.axis("off")

    if title:
        plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
