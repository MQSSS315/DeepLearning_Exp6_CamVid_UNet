import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from dataset import SPLITS, check_camvid_dataset, decode_mask, list_image_files
from utils import ensure_dir, load_class_dict, load_config


def count_class_pixels(root_dir, class_names, colors):
    num_classes = len(class_names)
    class_counts = np.zeros(num_classes, dtype=np.int64)

    print("\nCounting class pixels from masks:")
    for split in SPLITS:
        mask_dir = root_dir / "masks" / split
        if not mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory does not exist: {mask_dir}")

        mask_paths = list_image_files(mask_dir)
        if not mask_paths:
            raise FileNotFoundError(f"No masks found in {mask_dir}")

        for mask_path in mask_paths:
            mask = Image.open(mask_path)
            label_mask = decode_mask(mask, colors)
            valid = (label_mask >= 0) & (label_mask < num_classes)

            invalid_count = int(label_mask.size - valid.sum())
            if invalid_count > 0:
                raise ValueError(
                    f"Mask contains {invalid_count} invalid pixels outside "
                    f"[0, {num_classes - 1}]: {mask_path}"
                )

            class_counts += np.bincount(
                label_mask.reshape(-1),
                minlength=num_classes,
            )[:num_classes]

        print(f"  {split}: counted {len(mask_paths)} masks")

    return class_counts


def save_class_distribution_figure(class_names, class_counts, save_path):
    ensure_dir(Path(save_path).parent)

    plt.figure(figsize=(16, 6))
    x = np.arange(len(class_names))
    plt.bar(x, class_counts, color="#4C78A8")
    plt.xticks(x, class_names, rotation=60, ha="right")
    plt.xlabel("Class")
    plt.ylabel("Pixel Count")
    plt.title("CamVid Class Pixel Distribution")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def print_class_counts(class_names, class_counts):
    print("\nClass pixel counts:")
    for class_name, count in zip(class_names, class_counts):
        print(f"  {class_name}: {int(count)}")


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
    check_camvid_dataset(config)

    root_dir = Path(config["data"]["root_dir"])
    class_dict_path = root_dir / "class_dict.csv"
    class_names, colors = load_class_dict(class_dict_path)

    class_counts = count_class_pixels(root_dir, class_names, colors)
    print_class_counts(class_names, class_counts)

    save_path = Path(config["paths"]["figure_dir"]) / "class_distribution.png"
    save_class_distribution_figure(class_names, class_counts, save_path)
    print(f"Saved class distribution figure to: {save_path}")

    print("\nDataset check passed.")


if __name__ == "__main__":
    main()
