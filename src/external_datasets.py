from pathlib import Path
import re
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from src import config
from src.dataset import get_transforms, make_worker_init_fn, oversample_to_max_class

DEFAULT_KAGGLE_DATASET = "pashacqu/alzheimers-dataset-4-class-of-images"
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Normalized (lowercase, stripped of spaces/underscores/hyphens) folder name -> Ordinal Label
_CANONICAL_FOLDER_TO_ORDINAL = {
    "nondemented": 0,
    "nondementia": 0,
    "noimpairment": 0,
    "nonimpairment": 0,
    "verymilddemented": 1,
    "verymilddementia": 1,
    "verymildimpairment": 1,
    "milddemented": 2,
    "milddementia": 2,
    "mildimpairment": 2,
    "moderatedemented": 3,
    "moderatedementia": 3,
    "moderateimpairment": 3,
}

# Folder-name -> Strict Ordinal Label (0 < 1 < 2 < 3)
# NOTE: External Kaggle/Mendeley/HF Alzheimer MRI datasets contain AXIAL slices
# labeled by clinical dementia severity (CDR-like), NOT coronal ERICA atrophy scores.
FOLDER_TO_ORDINAL = {
    "nondemented": 0,
    "NonDemented": 0,
    "non demented": 0,
    "non_demented": 0,
    "non-demented": 0,
    "verymilddemented": 1,
    "VeryMildDemented": 1,
    "very mild demented": 1,
    "very_mild_demented": 1,
    "very-mild-demented": 1,
    "milddemented": 2,
    "MildDemented": 2,
    "mild demented": 2,
    "mild_demented": 2,
    "mild-demented": 2,
    "moderatedemented": 3,
    "ModerateDemented": 3,
    "moderate demented": 3,
    "moderate_demented": 3,
    "moderate-demented": 3,
}


def _normalize_folder_name(name):
    return re.sub(r"[\s_\-]+", "", name.strip().lower())


def _resolve_ordinal_label(folder_name):
    raw_key = folder_name.strip().lower()
    if raw_key in FOLDER_TO_ORDINAL:
        return FOLDER_TO_ORDINAL[raw_key]
    return _CANONICAL_FOLDER_TO_ORDINAL.get(_normalize_folder_name(folder_name))

# Hugging Face Falah/Alzheimer_MRI raw integer -> Strict Ordinal Label
# Raw HF: 0=Mild, 1=Moderate, 2=Non, 3=VeryMild
HF_TO_ORDINAL = {
    2: 0,  # Non_Demented -> 0
    3: 1,  # Very_Mild_Demented -> 1
    0: 2,  # Mild_Demented -> 2
    1: 3,  # Moderate_Demented -> 3
}

_TEST_DIR_TOKENS = {
    "test",
    "testing",
    "testset",
    "test_set",
    "original",
    "originaldataset",
    "original_dataset",
}
_VAL_DIR_TOKENS = {"val", "valid", "validation", "valset", "val_set"}


def _classify_split_from_parts(parts):
    """
    Classifies a file into 'test', 'val', or 'train' using exact lowercased
    directory names (not substring matching inside unrelated folder names).
    """
    dir_tokens = {p.strip().lower() for p in parts[:-1]}
    if dir_tokens & _TEST_DIR_TOKENS:
        return "test"
    if dir_tokens & _VAL_DIR_TOKENS:
        return "val"
    return "train"


def _expand_external_rows(df, split_hemispheres=False):
    """Expands image-level DataFrame to hemisphere rows AFTER splitting to prevent leakage."""
    if df.empty:
        return df.copy()
    if not split_hemispheres:
        out = df.copy()
        out["side"] = "FULL"
        return out.reset_index(drop=True)

    rows = []
    for _, row in df.iterrows():
        for side in ("R", "L"):
            item = row.to_dict()
            item["side"] = side
            rows.append(item)
    return pd.DataFrame(rows)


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
            with Image.open(row["image_path"]) as im:
                img = im.convert("RGB")

        if self.split_hemispheres:
            w, h = img.size
            mid_x = w // 2
            if row["side"] == "R":
                img = img.crop((0, 0, mid_x, h))
            else:
                img = ImageOps.mirror(img.crop((w - mid_x, 0, w, h)))

        if self.transform:
            img = self.transform(img)

        label = torch.tensor(int(row["label"]), dtype=torch.long)
        return img, label, row["side"], row["File"]


def _scan_folder_dataset(root_dir):
    """
    Scans Kaggle or Mendeley directory trees at the IMAGE level and separates
    train, val, and test splits using exact directory names.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"External dataset root_dir does not exist: {root}")

    splits = {"train": [], "val": [], "test": []}
    unmatched_dirs = set()
    for img_path in sorted(root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            continue
        label = _resolve_ordinal_label(img_path.parent.name)
        if label is None:
            unmatched_dirs.add(str(img_path.parent.relative_to(root)))
            continue

        rel_parts = img_path.relative_to(root).parts
        split = _classify_split_from_parts(rel_parts)
        splits[split].append({
            "File": str(img_path.relative_to(root).with_suffix("")),
            "image_path": str(img_path),
            "pil_image": None,
            "label": label,
            "side": "FULL",
        })

    if not splits["train"] and unmatched_dirs:
        sample = sorted(unmatched_dirs)[:10]
        print(
            f"[WARNING] No matching class folders found under {root}. "
            f"Unmatched image directories (up to 10): {sample}"
        )

    train_df = pd.DataFrame(splits["train"])
    val_df = pd.DataFrame(splits["val"])
    test_df = pd.DataFrame(splits["test"])

    if not train_df.empty and not test_df.empty:
        train_dir_tokens = {
            p.strip().lower()
            for f in train_df["File"]
            for p in Path(f).parts[:-1]
        }
        test_dir_tokens = {
            p.strip().lower()
            for f in test_df["File"]
            for p in Path(f).parts[:-1]
        }
        if any("augment" in tok for tok in train_dir_tokens) and (
            test_dir_tokens & {"original", "originaldataset", "original_dataset"}
        ):
            print(
                "[WARNING] Detected Augmented train folder alongside Original test folder. "
                "Kaggle's Augmented Alzheimer MRI dataset is known to leak augmented copies "
                "of Original images into train; interpret test metrics cautiously."
            )

    return train_df, val_df, test_df


def download_kaggle_dataset(dataset_slug=DEFAULT_KAGGLE_DATASET):
    """Downloads a Kaggle dataset using kagglehub and returns the local root Path."""
    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "kagglehub is required to auto-download Kaggle datasets. "
            "Install it with `pip install kagglehub` (or pass --external-root)."
        ) from exc

    path = Path(kagglehub.dataset_download(dataset_slug))
    print(f"[kaggle] Downloaded '{dataset_slug}' to: {path}")
    return path


def _load_hf_falah():
    """Loads Falah/Alzheimer_MRI from Hugging Face at the IMAGE level."""
    from datasets import load_dataset

    ds = load_dataset("Falah/Alzheimer_MRI")

    def _to_df(split_name):
        rows = []
        for idx, item in enumerate(ds[split_name]):
            rows.append({
                "File": f"hf_{split_name}_{idx}",
                "image_path": None,
                "pil_image": item["image"],
                "label": HF_TO_ORDINAL[int(item["label"])],
                "side": "FULL",
            })
        return pd.DataFrame(rows)

    return _to_df("train"), pd.DataFrame(), _to_df("test")


def _build_external_loader(dataset, batch_size, shuffle, num_workers, seed):
    use_pin = torch.cuda.is_available()
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": use_pin,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["worker_init_fn"] = make_worker_init_fn(seed)
    if shuffle:
        g = torch.Generator()
        g.manual_seed(seed)
        kwargs["generator"] = g
    return DataLoader(dataset, **kwargs)


def get_external_dataloaders(
    source,
    root_dir=None,
    backbone="biomedclip",
    split_hemispheres=False,
    oversample_train=False,
    val_ratio=0.15,
    test_ratio=0.15,
    batch_size=None,
    num_workers=0,
    seed=None,
    pad_to_square=None,
    kaggle_dataset=None,
):
    """
    Loads external Alzheimer MRI datasets (Kaggle, Mendeley, Hugging Face).

    NOTE: These datasets contain axial dementia-severity slices (CDR-like),
    not coronal ERICA medial temporal atrophy ratings.

    Splits are performed strictly at the IMAGE level BEFORE optional hemisphere
    expansion to prevent Left/Right leakage across train/val/test.
    """
    seed = config.RANDOM_SEED if seed is None else seed
    if split_hemispheres:
        print(
            "[WARNING] split_hemispheres=True on external axial MRI datasets splits "
            "across the axial midline, which does not match coronal mta_erica_ geometry."
        )

    if source in ("kaggle", "mendeley"):
        if root_dir is None:
            if source == "kaggle" and kaggle_dataset:
                root_dir = download_kaggle_dataset(kaggle_dataset)
            else:
                raise ValueError(
                    f"root_dir is required for source='{source}'"
                    + (" (or pass kaggle_dataset=...)" if source == "kaggle" else "")
                )
        full_train_df, explicit_val_df, test_df = _scan_folder_dataset(root_dir)
    elif source == "huggingface":
        full_train_df, explicit_val_df, test_df = _load_hf_falah()
        if num_workers > 0:
            print(
                "[WARNING] Forcing num_workers=0 for source='huggingface' to avoid "
                "pickling/duplicating in-memory PIL images across worker processes."
            )
            num_workers = 0
    else:
        raise ValueError("source must be 'kaggle', 'mendeley', or 'huggingface'")

    if full_train_df.empty:
        raise ValueError(
            f"No training images found for source='{source}' "
            f"(root_dir={root_dir!r}). Check folder names against FOLDER_TO_ORDINAL."
        )

    # If no explicit test split directory was detected, carve one out at the IMAGE level
    if test_df.empty:
        print(
            f"[{source}] No explicit test split found; carving out {test_ratio:.0%} "
            "stratified test set at the image level."
        )
        sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        trval_idx, te_idx = next(sss_test.split(full_train_df, full_train_df["label"]))
        test_df = full_train_df.iloc[te_idx].reset_index(drop=True)
        full_train_df = full_train_df.iloc[trval_idx].reset_index(drop=True)

    # Use explicit val folder if present; otherwise carve out from train at IMAGE level
    if not explicit_val_df.empty:
        train_img_df = full_train_df.reset_index(drop=True)
        val_img_df = explicit_val_df.reset_index(drop=True)
    else:
        sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        tr_idx, va_idx = next(sss_val.split(full_train_df, full_train_df["label"]))
        train_img_df = full_train_df.iloc[tr_idx].reset_index(drop=True)
        val_img_df = full_train_df.iloc[va_idx].reset_index(drop=True)

    # Expand to hemispheres ONLY AFTER splitting to eliminate R/L leakage
    train_df = _expand_external_rows(train_img_df, split_hemispheres=split_hemispheres)
    val_df = _expand_external_rows(val_img_df, split_hemispheres=split_hemispheres)
    test_df = _expand_external_rows(test_df, split_hemispheres=split_hemispheres)

    if oversample_train:
        before = train_df["label"].value_counts().sort_index().to_dict()
        train_df = oversample_to_max_class(train_df, seed=seed)
        after = train_df["label"].value_counts().sort_index().to_dict()
        print(f"[{source}] Oversampled Train: {before} -> {after}")

    print(
        f"[{source}] Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)}\n"
        f"  Train Class Counts: {train_df['label'].value_counts().sort_index().to_dict()}\n"
        f"  Test Class Counts:  {test_df['label'].value_counts().sort_index().to_dict()}"
    )

    if pad_to_square is None:
        pad_to_square = split_hemispheres
    train_tfms, val_tfms = get_transforms(backbone=backbone, pad_to_square=pad_to_square)
    bs = batch_size or config.BATCH_SIZE

    train_loader = _build_external_loader(
        ExternalMRIDataset(train_df, train_tfms, split_hemispheres),
        batch_size=bs,
        shuffle=True,
        num_workers=num_workers,
        seed=seed,
    )
    val_loader = _build_external_loader(
        ExternalMRIDataset(val_df, val_tfms, split_hemispheres),
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )
    test_loader = _build_external_loader(
        ExternalMRIDataset(test_df, val_tfms, split_hemispheres),
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )
    return train_loader, val_loader, test_loader
