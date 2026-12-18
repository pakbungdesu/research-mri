from pathlib import Path
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from src import config
from src.dataset import get_transforms, oversample_to_max_class

# Folder-name -> Strict Ordinal Label (0 < 1 < 2 < 3)
FOLDER_TO_ORDINAL = {
    "nondemented": 0,
    "non demented": 0,
    "non_demented": 0,
    "verymilddemented": 1,
    "very mild demented": 1,
    "very_mild_demented": 1,
    "milddemented": 2,
    "mild demented": 2,
    "mild_demented": 2,
    "moderatedemented": 3,
    "moderate demented": 3,
    "moderate_demented": 3,
}

# Hugging Face Falah/Alzheimer_MRI raw integer -> Strict Ordinal Label
# Raw HF: 0=Mild, 1=Moderate, 2=Non, 3=VeryMild
HF_TO_ORDINAL = {
    2: 0,  # Non_Demented -> 0
    3: 1,  # Very_Mild_Demented -> 1
    0: 2,  # Mild_Demented -> 2
    1: 3,  # Moderate_Demented -> 3
}


class ExternalMRIDataset(Dataset):
    """Unified Dataset for Kaggle, Mendeley (file paths), and Hugging Face (PIL images)."""

    def __init__(self, dataframe, transform=None, split_hemispheres=False):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.split_hemispheres = split_hemispheres

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        if "pil_image" in row and row["pil_image"] is not None:
            img = row["pil_image"].convert("RGB")
        else:
            img = Image.open(row["image_path"]).convert("RGB")

        if self.split_hemispheres:
            w, h = img.size
            mid_x = w // 2
            if row["side"] == "R":
                img = img.crop((0, 0, mid_x, h))
            else:
                img = ImageOps.mirror(img.crop((mid_x, 0, w, h)))

        if self.transform:
            img = self.transform(img)

        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return img, label, row["side"], row["File"]


def _scan_folder_dataset(root_dir, split_hemispheres=False):
    """Scans Kaggle or Mendeley directory trees and separates train vs. test/original splits."""
    root = Path(root_dir)
    train_rows, test_rows = [], []
    sides = ["R", "L"] if split_hemispheres else ["R"]

    for img_path in root.rglob("*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        folder_key = img_path.parent.name.strip().lower()
        if folder_key not in FOLDER_TO_ORDINAL:
            continue

        label = FOLDER_TO_ORDINAL[folder_key]
        parts_str = " ".join(p.lower() for p in img_path.parts)
        is_test = any(k in parts_str for k in ("test", "original", "val"))

        for side in sides:
            rec = {
                "File": img_path.stem,
                "image_path": str(img_path),
                "pil_image": None,
                "label": label,
                "side": side,
            }
            if is_test:
                test_rows.append(rec)
            else:
                train_rows.append(rec)

    return pd.DataFrame(train_rows), pd.DataFrame(test_rows)


def _load_hf_falah(split_hemispheres=False):
    """Loads Falah/Alzheimer_MRI from Hugging Face and fixes its alphabetical label order."""
    from datasets import load_dataset

    ds = load_dataset("Falah/Alzheimer_MRI")
    sides = ["R", "L"] if split_hemispheres else ["R"]

    def _to_df(split_name):
        rows = []
        for idx, item in enumerate(ds[split_name]):
            ordinal_label = HF_TO_ORDINAL[int(item["label"])]
            for side in sides:
                rows.append({
                    "File": f"hf_{split_name}_{idx}",
                    "image_path": None,
                    "pil_image": item["image"],
                    "label": ordinal_label,
                    "side": side,
                })
        return pd.DataFrame(rows)

    return _to_df("train"), _to_df("test")


def get_external_dataloaders(
    source,
    root_dir=None,
    backbone="biomedclip",
    split_hemispheres=False,
    oversample_train=True,
    val_ratio=0.15,
    batch_size=None,
    num_workers=2,
):
    """
    source: 'kaggle' | 'mendeley' | 'huggingface'
    root_dir: required for 'kaggle' and 'mendeley'
    """
    if source in ("kaggle", "mendeley"):
        if root_dir is None:
            raise ValueError(f"root_dir is required for source='{source}'")
        full_train_df, test_df = _scan_folder_dataset(root_dir, split_hemispheres)
    elif source == "huggingface":
        full_train_df, test_df = _load_hf_falah(split_hemispheres)
    else:
        raise ValueError("source must be 'kaggle', 'mendeley', or 'huggingface'")

    # Carve out a stratified validation split from train for early stopping & threshold tuning
    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=config.RANDOM_SEED
    )
    tr_idx, va_idx = next(sss.split(full_train_df, full_train_df["label"]))
    train_df = full_train_df.iloc[tr_idx].reset_index(drop=True)
    val_df = full_train_df.iloc[va_idx].reset_index(drop=True)

    if oversample_train:
        before = train_df["label"].value_counts().sort_index().to_dict()
        train_df = oversample_to_max_class(train_df, seed=config.RANDOM_SEED)
        after = train_df["label"].value_counts().sort_index().to_dict()
        print(f"[{source}] Oversampled Train: {before} -> {after}")

    print(
        f"[{source}] Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)}\n"
        f"  Test Class Counts: {test_df['label'].value_counts().sort_index().to_dict()}"
    )

    train_tfms, val_tfms = get_transforms(backbone=backbone)
    bs = batch_size or config.BATCH_SIZE
    loader_kwargs = {
        "batch_size": bs,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(
        ExternalMRIDataset(train_df, train_tfms, split_hemispheres),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        ExternalMRIDataset(val_df, val_tfms, split_hemispheres),
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        ExternalMRIDataset(test_df, val_tfms, split_hemispheres),
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, test_loader
