import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CamVidDataset
from model_unet import UNet
from utils import get_device, load_config, mask_to_color, save_prediction_figure


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/camvid_unet.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_unet.pth")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--num-samples", type=int, default=8)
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
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    num_classes = len(dataset.class_names)

    model = UNet(
        in_channels=3,
        num_classes=num_classes,
        base_channels=config["model"]["base_channels"],
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_dir = Path(config["paths"]["prediction_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, batch in enumerate(tqdm(loader, desc="Predict")):
        if idx >= args.num_samples:
            break

        image = batch["image"].to(device)
        true_mask = batch["mask"][0].numpy()
        logits = model(image)
        pred_mask = torch.argmax(logits, dim=1)[0].cpu().numpy()

        image_name = Path(batch["image_path"][0]).stem
        color_mask = mask_to_color(pred_mask, dataset.colors)
        mask_path = output_dir / f"{image_name}_pred_mask.png"
        figure_path = output_dir / f"{image_name}_comparison.png"

        from PIL import Image

        Image.fromarray(color_mask).save(mask_path)
        save_prediction_figure(
            batch["image"][0],
            true_mask,
            pred_mask,
            dataset.colors,
            figure_path,
            title=image_name,
        )

    print(f"Saved predictions to {output_dir}")


if __name__ == "__main__":
    main()
