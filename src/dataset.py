import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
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
            # Use min_stage as well so Class 0 subjects are explicitly stratified
            row["min_stage"] = min(int(row["ERICA_RIGHT"]), int(row["ERICA_LEFT"]))
            row["max_stage"] = max(int(row["ERICA_RIGHT"]), int(row["ERICA_LEFT"]))
            records.append(row)

    return pd.DataFrame(records)


def expand_hemispheres(df):
    """
    Expands each scan row into two independent hemisphere samples ('R' and 'L'),
    doubling the dataset size while preserving subject_id for leak-free splitting.
    """
    hemi_records = []
    for _, row in df.iterrows():
        for side, col in [("R", "ERICA_RIGHT"), ("L", "ERICA_LEFT")]:
            item = row.to_dict()
            item["side"] = side
            item["label"] = int(row[col])
            hemi_records.append(item)
    return pd.DataFrame(hemi_records)


class ZScoreNormalize:
    """Compute z-score on brain foreground pixels only, keeping background at 0."""

    def __call__(self, tensor):
        mask = tensor > 0.05
        if mask.any():
            mean = tensor[mask].mean()
            std = tensor[mask].std()
            tensor = (tensor - mean) / (std + 1e-8)
            tensor[~mask] = 0.0
        return tensor


class ForegroundGaussianNoise:
    """Adds light Gaussian noise only to non-zero brain pixels."""

    def __init__(self, std=0.05, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            mask = tensor != 0.0
            noise = torch.randn_like(tensor) * self.std
            tensor = tensor + noise * mask
        return tensor


class BrainHemisphereDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB").crop(config.CROP_BOX)

        w, h = img.size
        mid_x = w // 2

        if row["side"] == "R":
            hemi_img = img.crop((0, 0, mid_x, h))
        else:
            hemi_img = ImageOps.mirror(img.crop((mid_x, 0, w, h)))

        if self.transform:
            hemi_img = self.transform(hemi_img)

        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return hemi_img, label, row["side"], row["File"]


def get_transforms():
    target_size = (config.IMG_SIZE, config.IMG_SIZE)

    train_tfms = transforms.Compose([
        transforms.Resize(target_size),
        transforms.RandomAffine(
            degrees=8,
            translate=(0.04, 0.04),
            scale=(0.95, 1.05),
        ),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.3),
        transforms.ToTensor(),
        ZScoreNormalize(),
        ForegroundGaussianNoise(std=0.05, p=0.5),
    ])

    val_tfms = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        ZScoreNormalize(),
    ])

    return train_tfms, val_tfms


def _stratified_group_holdout(full_df, test_size=0.15):
    """Uses StratifiedGroupKFold so Class 0 and Class 1 subjects are represented in Test."""
    n_splits = max(2, round(1.0 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    # Stratify on min_stage so Class 0 subjects are evenly distributed
    train_idx, test_idx = next(
        sgkf.split(full_df, y=full_df["min_stage"], groups=full_df["subject_id"])
    )
    return full_df.iloc[train_idx].reset_index(drop=True), full_df.iloc[test_idx].reset_index(drop=True)


def get_train_test_dataloaders(test_size=0.15):
    """Splits data into Stratified Train and Test grouped by subject_id."""
    full_df = load_matched_records()
    train_tfms, val_tfms = get_transforms()

    raw_train_df, raw_test_df = _stratified_group_holdout(full_df, test_size=test_size)
    train_df = expand_hemispheres(raw_train_df)
    test_df = expand_hemispheres(raw_test_df)

    print(f"Train Hemispheres: {len(train_df)} | Test Hemispheres: {len(test_df)}")

    train_loader = DataLoader(
        BrainHemisphereDataset(train_df, train_tfms),
        batch_size=config.BATCH_SIZE,
        shuffle=True,
    )
    test_loader = DataLoader(
        BrainHemisphereDataset(test_df, val_tfms),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )
    return train_loader, test_loader


def get_kfold_dataloaders(n_splits=5, test_size=0.15):
    full_df = load_matched_records()
    train_tfms, val_tfms = get_transforms()

    # 1. Hold out final Test set with StratifiedGroupKFold (prevents 0 support for Class 0)
    train_val_df, raw_test_df = _stratified_group_holdout(full_df, test_size=test_size)
    test_df = expand_hemispheres(raw_test_df)

    test_loader = DataLoader(
        BrainHemisphereDataset(test_df, val_tfms),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    # 2. Stratified K-Fold grouped by Subject ID
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    folds = []

    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(train_val_df, y=train_val_df["min_stage"], groups=train_val_df["subject_id"]),
        start=1,
    ):
        raw_train_df = expand_hemispheres(train_val_df.iloc[train_idx])
        val_df = expand_hemispheres(train_val_df.iloc[val_idx])

        print(f"Fold {fold}: Train Hemispheres={len(raw_train_df)} | Val Hemispheres={len(val_df)}")

        train_loader = DataLoader(
            BrainHemisphereDataset(raw_train_df, train_tfms),
            batch_size=config.BATCH_SIZE,
            shuffle=True,
        )
        val_loader = DataLoader(
            BrainHemisphereDataset(val_df, val_tfms),
            batch_size=config.BATCH_SIZE,
            shuffle=False,
        )
        folds.append((fold, train_loader, val_loader))

    return folds, test_loader