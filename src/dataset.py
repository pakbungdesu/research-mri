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
            r_stage = int(row["ERICA_RIGHT"])
            l_stage = int(row["ERICA_LEFT"])
            row["min_stage"] = min(r_stage, l_stage)
            row["max_stage"] = max(r_stage, l_stage)
            # Composite stratification key to balance both hemispheres across splits
            row["strat_key"] = f"{row['min_stage']}_{row['max_stage']}"
            records.append(row)

    full_df = pd.DataFrame(records)
    # Fallback to min_stage for any rare strat_key with fewer than 5 occurrences
    if not full_df.empty:
        key_counts = full_df["strat_key"].value_counts()
        rare_keys = key_counts[key_counts < 5].index
        full_df.loc[full_df["strat_key"].isin(rare_keys), "strat_key"] = (
            full_df.loc[full_df["strat_key"].isin(rare_keys), "min_stage"].astype(str)
        )
    return full_df


def expand_hemispheres(df):
    hemi_records = []
    for _, row in df.iterrows():
        for side, col in [("R", "ERICA_RIGHT"), ("L", "ERICA_LEFT")]:
            item = row.to_dict()
            item["side"] = side
            item["label"] = int(row[col])
            hemi_records.append(item)
    return pd.DataFrame(hemi_records)


def oversample_to_max_class(df, seed=42):
    """
    Oversamples minority classes in the training DataFrame so every class
    has the exact same number of samples as the largest class.
    """
    class_counts = df["label"].value_counts()
    max_count = class_counts.max()

    balanced_parts = []
    for label_val, group_df in df.groupby("label"):
        n_missing = max_count - len(group_df)
        if n_missing > 0:
            # Keep all original rows + sample the remaining difference with replacement
            extra_rows = group_df.sample(n=n_missing, replace=True, random_state=seed + int(label_val))
            balanced_parts.append(pd.concat([group_df, extra_rows], ignore_index=True))
        else:
            balanced_parts.append(group_df)

    # Combine and shuffle rows
    balanced_df = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return balanced_df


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
    """
    Adds light Gaussian noise only to non-zero brain pixels.
    Designed to run on [0, 1] tensors BEFORE channel normalization.
    """

    def __init__(self, std=0.02, p=0.5):
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            mask = tensor > 0.05
            noise = torch.randn_like(tensor) * self.std
            tensor = torch.clamp(tensor + noise * mask, 0.0, 1.0)
        return tensor


class RandomGamma:
    """Mild non-linear gamma contrast adjustment on [0, 1] brain foreground."""

    def __init__(self, gamma_range=(0.85, 1.15), p=0.5):
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, tensor):
        if torch.rand(1).item() < self.p:
            gamma = torch.empty(1).uniform_(*self.gamma_range).item()
            tensor = torch.pow(tensor.clamp(min=1e-6), gamma)
            tensor[tensor <= 1e-5] = 0.0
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


def get_transforms(backbone="radimagenet_resnet50"):
    target_size = (config.IMG_SIZE, config.IMG_SIZE)

    if backbone == "biomedclip":
        # Native BiomedCLIP / OpenAI CLIP normalization stats
        norm_step = transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
    elif backbone == "radimagenet_resnet50":
        # Official RadImageNet preprocessing uses BGR images scaled to [-1, 1].
        norm_step = transforms.Compose([
            transforms.Lambda(lambda tensor: tensor[[2, 1, 0]]),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
    else:
        norm_step = ZScoreNormalize()

    # ForegroundGaussianNoise and RandomGamma are applied BEFORE norm_step
    # while background pixels are strictly ~0.0 in [0, 1] range.
    train_tfms = transforms.Compose([
        transforms.Resize(target_size),
        transforms.RandomAffine(
            degrees=8,
            translate=(0.04, 0.04),
            scale=(0.95, 1.05),
        ),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.25),
        transforms.ToTensor(),
        RandomGamma(gamma_range=(0.85, 1.15), p=0.5),
        ForegroundGaussianNoise(std=0.02, p=0.5),
        norm_step,
    ])

    val_tfms = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        norm_step,
    ])

    return train_tfms, val_tfms


def _stratified_group_holdout(full_df, test_size=0.15):
    n_splits = max(2, round(1.0 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    strat_col = "strat_key" if "strat_key" in full_df.columns else "min_stage"
    train_idx, test_idx = next(
        sgkf.split(full_df, y=full_df[strat_col], groups=full_df["subject_id"])
    )
    return full_df.iloc[train_idx].reset_index(drop=True), full_df.iloc[test_idx].reset_index(drop=True)


def get_train_test_dataloaders(test_size=0.15, backbone="radimagenet_resnet50", oversample=True):
    full_df = load_matched_records()
    train_tfms, val_tfms = get_transforms(backbone=backbone)

    raw_train_df, raw_test_df = _stratified_group_holdout(full_df, test_size=test_size)
    train_df = expand_hemispheres(raw_train_df)
    test_df = expand_hemispheres(raw_test_df)

    if oversample:
        before_counts = train_df["label"].value_counts().sort_index().to_dict()
        train_df = oversample_to_max_class(train_df, seed=config.RANDOM_SEED)
        after_counts = train_df["label"].value_counts().sort_index().to_dict()
        print(f"Oversampled Train Class Counts: {before_counts} -> {after_counts}")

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


def get_kfold_dataloaders(n_splits=5, test_size=0.15, backbone="radimagenet_resnet50", oversample=True):
    full_df = load_matched_records()
    train_tfms, val_tfms = get_transforms(backbone=backbone)

    train_val_df, raw_test_df = _stratified_group_holdout(full_df, test_size=test_size)
    test_df = expand_hemispheres(raw_test_df)

    test_loader = DataLoader(
        BrainHemisphereDataset(test_df, val_tfms),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_SEED)
    strat_col = "strat_key" if "strat_key" in train_val_df.columns else "min_stage"
    folds = []

    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(train_val_df, y=train_val_df[strat_col], groups=train_val_df["subject_id"]),
        start=1,
    ):
        raw_train_df = expand_hemispheres(train_val_df.iloc[train_idx])
        val_df = expand_hemispheres(train_val_df.iloc[val_idx])

        if oversample:
            before_counts = raw_train_df["label"].value_counts().sort_index().to_dict()
            raw_train_df = oversample_to_max_class(
                raw_train_df, seed=config.RANDOM_SEED + fold
            )
            after_counts = raw_train_df["label"].value_counts().sort_index().to_dict()
            print(
                f"Fold {fold}: Oversampled Train {before_counts} -> {after_counts} "
                f"(Total={len(raw_train_df)}) | Val Hemispheres={len(val_df)}"
            )
        else:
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