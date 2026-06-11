import argparse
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
    get_device,
    load_config,
    save_json,
)


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    running_loss = 0.0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for batch in tqdm(loader, desc="Evaluate"):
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
    metrics["loss"] = running_loss / len(loader.dataset)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/camvid_unet.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_unet.pth")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    config = load_config(args.config)
    device = get_device()
    print(f"Using device: {device}")

    dataset = CamVidDataset(
        root_dir=config["data"]["root_dir"],
        split=args.split,
        image_size=config["data"]["image_size"],
        class_dict_path=Path(config["data"]["root_dir"]) / "class_dict.csv",
        augment=False,
    )
    num_classes = len(dataset.class_names)
    loader = DataLoader(
        dataset,
        batch_size=config["eval"]["batch_size"],
        shuffle=False,
        num_workers=config["train"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    model = UNet(
        in_channels=3,
        num_classes=num_classes,
        base_channels=config["model"]["base_channels"],
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), device, num_classes)
    metrics["class_names"] = dataset.class_names

    output_path = Path(config["paths"]["log_dir"]) / f"{args.split}_metrics.json"
    save_json(metrics, output_path)

    print(f"{args.split} loss: {metrics['loss']:.4f}")
    print(f"{args.split} Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
    print(f"{args.split} Mean IoU: {metrics['mean_iou']:.4f}")
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
