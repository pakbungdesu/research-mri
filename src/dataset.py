import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from src import config


def load_matched_records():
    """Reads CSV, matches mta_erica_ images recursively, and returns a clean DataFrame."""
    df = pd.read_csv(config.CSV_PATH).dropna(axis=1, how="all")
    label_map = df.set_index("File").to_dict(orient="index")

    records = []
    for img_path in config.IMAGES_DIR.rglob("*.png"):
        if not img_path.name.startswith("mta_erica_"):
            continue

        scan_id = img_path.parent.name
        if scan_id in label_map:
            row = label_map[scan_id].copy()
            row["File"] = scan_id
            row["image_path"] = str(img_path)
            row["subject_id"] = scan_id.split("_")[0]
            # Stratification helper key (most severe stage between Left and Right)
            row["max_stage"] = max(int(row["ERICA_RIGHT"]), int(row["ERICA_LEFT"]))
            records.append(row)

    return pd.DataFrame(records)


def balance_train_dataframe(train_df, max_multiplier=4, random_state=42):
    """
    Balances classes in train_df by oversampling minority (ERICA_RIGHT, ERICA_LEFT)
    combinations up to max_count, capped at max_multiplier * original_count to avoid
    overfitting on ultra-rare pairs.

    args:
        train_df (pd.DataFrame): Training records with 'ERICA_RIGHT' and 'ERICA_LEFT'.
        max_multiplier (int): Maximum times a minority class can be multiplied.
        random_state (int): Seed for reproducibility.
    returns:
        pd.DataFrame: Balanced and shuffled training DataFrame.
    """
    df = train_df.copy()
    df["joint_class"] = (
        df["ERICA_RIGHT"].astype(int).astype(str)
        + "_"
        + df["ERICA_LEFT"].astype(int).astype(str)
    )

    max_count = df["joint_class"].value_counts().max()
    balanced_parts = []

    for _, group in df.groupby("joint_class"):
        target_count = min(max_count, len(group) * max_multiplier)
        if len(group) < target_count:
            oversampled = group.sample(
                n=target_count, replace=True, random_state=random_state
            )
            balanced_parts.append(oversampled)
        else:
            balanced_parts.append(group)

    return (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .drop(columns=["joint_class", "max_stage"], errors="ignore")
        .reset_index(drop=True)
    )


class BrainMRIDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB").crop(config.CROP_BOX)

        if self.transform:
            img = self.transform(img)

        labels = {
            "erica_r": torch.tensor(int(row["ERICA_RIGHT"]), dtype=torch.long),
            "erica_l": torch.tensor(int(row["ERICA_LEFT"]), dtype=torch.long),
        }
        return img, labels


def get_transforms():
    """Returns training (with safe MRI augmentations) and validation/test transforms."""
    target_size = (config.IMG_SIZE, config.IMG_SIZE)
    imagenet_normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    train_tfms = transforms.Compose([
        transforms.Resize(target_size),
        transforms.RandomAffine(
            degrees=8,               # Safe minor rotation
            translate=(0.04, 0.04),  # Safe minor shifting
            scale=(0.96, 1.04)       # Safe minor scaling
        ),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Safe intensity tweaks
        transforms.ToTensor(),
        imagenet_normalize
    ])

    val_tfms = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        imagenet_normalize
    ])

    return train_tfms, val_tfms


def get_kfold_dataloaders(n_splits=5, test_size=0.15):
    """
    Holds out an untouched test set first, then yields (fold, train_loader, val_loader)
    using StratifiedGroupKFold with class-balanced augmentation on training splits only.
    """
    full_df = load_matched_records()
    train_tfms, val_tfms = get_transforms()

    # 1. Hold out final Test set grouped by Subject ID
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config.RANDOM_SEED)
    train_val_idx, test_idx = next(gss_test.split(full_df, groups=full_df["subject_id"]))
    train_val_df = full_df.iloc[train_val_idx].reset_index(drop=True)
    test_df = full_df.iloc[test_idx].reset_index(drop=True)

    test_loader = DataLoader(
        BrainMRIDataset(test_df, val_tfms), batch_size=config.BATCH_SIZE, shuffle=False
    )

    # 2. Stratified K-Fold grouped by Subject ID (preserves stage proportions across folds)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    folds = []

    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(train_val_df, y=train_val_df["max_stage"], groups=train_val_df["subject_id"]),
        start=1,
    ):
        raw_train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
        val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

        balanced_train_df = balance_train_dataframe(
            raw_train_df, random_state=config.RANDOM_SEED + fold
        )
        print(
            f"Fold {fold}: Raw Train={len(raw_train_df)} -> "
            f"Balanced Train={len(balanced_train_df)} | Val={len(val_df)}"
        )

        train_loader = DataLoader(
            BrainMRIDataset(balanced_train_df, train_tfms),
            batch_size=config.BATCH_SIZE,
            shuffle=True,
        )
        val_loader = DataLoader(
            BrainMRIDataset(val_df, val_tfms),
            batch_size=config.BATCH_SIZE,
            shuffle=False,
        )
        folds.append((fold, train_loader, val_loader))

    return folds, test_loader