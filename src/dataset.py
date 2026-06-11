import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import color_to_mask, ensure_dir, load_class_dict, mask_to_color


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ["train", "val", "test"]


def list_image_files(directory):
    return sorted(
        path for path in directory.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_mask_path(mask_dir, image_path):
    candidates = [
        mask_dir / image_path.name,
        mask_dir / f"{image_path.stem}_L{image_path.suffix}",
        mask_dir / f"{image_path.stem}_mask{image_path.suffix}",
        mask_dir / f"{image_path.stem}.png",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def decode_mask(mask, colors):
    if mask.mode == "RGB":
        return color_to_mask(mask, colors)

    mask_array = np.asarray(mask)
    if mask_array.ndim == 3 and mask_array.shape[2] >= 3:
        return color_to_mask(mask.convert("RGB"), colors)

    return mask_array.astype(np.int64)


class CamVidDataset(Dataset):
    def __init__(
        self,
        root_dir,
        split,
        image_size=(256, 256),
        class_dict_path=None,
        augment=False,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_dir = self.root_dir / "images" / split
        self.mask_dir = self.root_dir / "masks" / split
        self.image_size = tuple(image_size)
        self.augment = augment

        if class_dict_path is None:
            class_dict_path = self.root_dir / "class_dict.csv"
        self.class_names, self.colors = load_class_dict(class_dict_path)

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
        if not self.mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory does not exist: {self.mask_dir}")

        self.image_paths = list_image_files(self.image_dir)
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

        self.pairs = []
        missing_masks = []
        for image_path in self.image_paths:
            mask_path = find_mask_path(self.mask_dir, image_path)
            if mask_path is None:
                missing_masks.append(image_path.name)
            else:
                self.pairs.append((image_path, mask_path))

        if missing_masks:
            preview = ", ".join(missing_masks[:10])
            raise FileNotFoundError(
                f"{len(missing_masks)} images in split '{split}' have no matching mask. "
                f"Examples: {preview}"
            )

        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        image = image.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
        mask = mask.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)

        if self.augment:
            image, mask = self._apply_train_transforms(image, mask)

        image_tensor = self.to_tensor(image).float()
        mask_array = decode_mask(mask, self.colors)
        mask_tensor = torch.from_numpy(mask_array).long()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }

    def _apply_train_transforms(self, image, mask):
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        brightness = random.uniform(0.8, 1.2)
        contrast = random.uniform(0.8, 1.2)
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        return image, mask

    def _find_mask_path(self, image_path):
        mask_path = find_mask_path(self.mask_dir, image_path)
        if mask_path is None:
            raise FileNotFoundError(f"No matching mask found for {image_path.name}")
        return mask_path


def save_dataset_check_figure(image_tensor, mask_tensor, colors, save_path):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = np.clip(image * std + mean, 0, 1)
    mask = mask_tensor.detach().cpu().numpy()
    color_mask = mask_to_color(mask, colors)

    ensure_dir(Path(save_path).parent)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Image")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(color_mask)
    plt.title("Mask")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def check_camvid_dataset(config):
    root_dir = Path(config["data"]["root_dir"])
    class_dict_path = root_dir / "class_dict.csv"
    image_size = tuple(config["data"].get("image_size", [256, 256]))
    batch_size = int(config["train"].get("batch_size", 4))

    if not class_dict_path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {class_dict_path}")

    class_names, colors = load_class_dict(class_dict_path)
    datasets = {}

    print("Dataset statistics:")
    for split in SPLITS:
        dataset = CamVidDataset(
            root_dir=root_dir,
            split=split,
            image_size=image_size,
            class_dict_path=class_dict_path,
            augment=(split == "train"),
        )
        mask_count = len(list_image_files(root_dir / "masks" / split))
        if len(dataset) != mask_count:
            raise ValueError(
                f"Image/mask count mismatch in split '{split}': "
                f"{len(dataset)} matched images vs {mask_count} masks."
            )
        datasets[split] = dataset
        print(f"  {split}: {len(dataset)} samples")

    print(f"Class count: {len(class_names)}")

    loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True)
    batch = next(iter(loader))
    print(f"One batch image shape: {tuple(batch['image'].shape)}")
    print(f"One batch mask shape:  {tuple(batch['mask'].shape)}")

    save_path = Path(config["paths"]["figure_dir"]) / "dataset_check.png"
    save_dataset_check_figure(
        batch["image"][0],
        batch["mask"][0],
        colors,
        save_path,
    )
    print(f"Saved dataset check figure to: {save_path}")

    return datasets
