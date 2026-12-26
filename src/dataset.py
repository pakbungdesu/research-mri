import random
import re
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from src import config

_FILENAME_RE = re.compile(r"^mta_erica_(sub-[^_]+_ses-[^_]+)_(\d+)\.png$")


def _parse_int_or_ignore(val):
    """Converts rating value to int, returning -1 for missing or non-numeric labels (e.g. 'NG')."""
    try:
        if pd.isna(val):
            return -1
        return int(float(val))
    except (ValueError, TypeError):
        return -1


def make_worker_init_fn(seed):
    """Returns a deterministic worker_init_fn for PyTorch DataLoader workers."""
    def _init_fn(worker_id):
        worker_seed = (seed + worker_id) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return _init_fn


def load_matched_records(
    csv_path=None,
    images_dir=None,
    n_splits=5,
    strict_filename_match=True,
    verbose=True,
):
    """
    Reads CSV, matches mta_erica_ images recursively, validates folder/filename
    consistency and duplicates, parses slice index and auxiliary rating scales,
    and returns a clean DataFrame with subject-safe stratification keys.
    """
    csv_path = csv_path or config.CSV_PATH
    images_dir = images_dir or config.IMAGES_DIR

    df = pd.read_csv(csv_path).dropna(axis=1, how="all")
    label_map = df.set_index("File").to_dict(orient="index")

    records = []
    skipped_mismatches = []
    unmatched_pngs = []
    seen_folders = {}

    for img_path in sorted(images_dir.rglob("*.png")):
        if not img_path.name.startswith("mta_erica_"):
            continue

        folder_scan_id = img_path.parent.name
        m = _FILENAME_RE.match(img_path.name)
        file_scan_id = m.group(1) if m else None
        slice_idx = int(m.group(2)) if m else -1

        if file_scan_id is not None and file_scan_id != folder_scan_id:
            skipped_mismatches.append((folder_scan_id, img_path.name))
            if strict_filename_match:
                continue

        if folder_scan_id not in label_map:
            unmatched_pngs.append(str(img_path))
            continue

        if folder_scan_id in seen_folders:
            if verbose:
                print(
                    f"[WARNING] Duplicate mta_erica PNG in folder '{folder_scan_id}': "
                    f"keeping '{seen_folders[folder_scan_id]}', skipping '{img_path.name}'"
                )
            continue
        seen_folders[folder_scan_id] = img_path.name

        row = label_map[folder_scan_id].copy()
        row["File"] = folder_scan_id
        row["image_path"] = str(img_path)
        row["subject_id"] = folder_scan_id.split("_")[0]
        row["slice_idx"] = slice_idx

        r_stage = int(row["ERICA_RIGHT"])
        l_stage = int(row["ERICA_LEFT"])
        row["min_stage"] = min(r_stage, l_stage)
        row["max_stage"] = max(r_stage, l_stage)
        # Composite stratification key to balance both hemispheres across splits
        row["strat_key"] = f"{row['min_stage']}_{row['max_stage']}"

        # Auxiliary visual rating scales (non-numeric e.g. 'NG' mapped to -1)
        row["MTA_RIGHT"] = _parse_int_or_ignore(row.get("MTA_RIGHT", -1))
        row["MTA_LEFT"] = _parse_int_or_ignore(row.get("MTA_LEFT", -1))
        row["GCA"] = _parse_int_or_ignore(row.get("GCA", -1))
        row["PA"] = _parse_int_or_ignore(row.get("PA", -1))

        records.append(row)

    full_df = pd.DataFrame(records)
    matched_ids = set(full_df["File"]) if not full_df.empty else set()
    unmatched_csv = len(set(label_map.keys()) - matched_ids)

    if verbose:
        print(
            f"[Dataset] Matched {len(full_df)} scans across "
            f"{full_df['subject_id'].nunique() if not full_df.empty else 0} subjects | "
            f"Skipped mismatches: {len(skipped_mismatches)} | "
            f"Unmatched PNGs: {len(unmatched_pngs)} | "
            f"CSV rows without PNG: {unmatched_csv}"
        )
        for folder_id, fname in skipped_mismatches:
            action = "skipped" if strict_filename_match else "kept (unverified)"
            print(f"  [Mismatch {action}] folder='{folder_id}' vs file='{fname}'")

    if not full_df.empty:
        # Normalize slice index to [0, 1] for optional metadata input
        valid_slices = full_df.loc[full_df["slice_idx"] >= 0, "slice_idx"]
        if len(valid_slices) > 0 and valid_slices.max() > valid_slices.min():
            full_df["slice_norm"] = (
                (full_df["slice_idx"] - valid_slices.min())
                / float(valid_slices.max() - valid_slices.min())
            ).clip(0.0, 1.0)
        else:
            full_df["slice_norm"] = 0.5

        # Merge any rare strat_key into an existing sufficiently populated key
        min_subjects = max(n_splits, 5)
        subj_counts = full_df.groupby("strat_key")["subject_id"].nunique()
        valid_keys = set(subj_counts[subj_counts >= min_subjects].index)
        rare_keys = set(subj_counts[subj_counts < min_subjects].index)
        if rare_keys and valid_keys:
            common_key = str(subj_counts.idxmax())
            for idx in full_df.index[full_df["strat_key"].isin(rare_keys)]:
                mn = int(full_df.at[idx, "min_stage"])
                mx = int(full_df.at[idx, "max_stage"])
                candidates = [f"{mn}_{mn}", f"{mx}_{mx}", f"{mn}_{mx}", f"{mn}_{mn+1}", f"{mx-1}_{mx}"]
                chosen = next((c for c in candidates if c in valid_keys), common_key)
                full_df.at[idx, "strat_key"] = chosen

    return full_df


def expand_hemispheres(df):
    hemi_records = []
    for _, row in df.iterrows():
        for side, erica_col, mta_col, side_id in [
            ("R", "ERICA_RIGHT", "MTA_RIGHT", 0.0),
            ("L", "ERICA_LEFT", "MTA_LEFT", 1.0),
        ]:
            item = row.to_dict()
            item["side"] = side
            item["side_id"] = side_id
            item["label"] = int(row[erica_col])
            item["mta_label"] = _parse_int_or_ignore(row.get(mta_col, -1))
            item["gca_label"] = _parse_int_or_ignore(row.get("GCA", -1))
            item["pa_label"] = _parse_int_or_ignore(row.get("PA", -1))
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
            extra_rows = group_df.sample(
                n=n_missing, replace=True, random_state=seed + int(label_val)
            )
            balanced_parts.append(pd.concat([group_df, extra_rows], ignore_index=True))
        else:
            balanced_parts.append(group_df)

    balanced_df = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return balanced_df


def summarize_dataframe(df, name="Split"):
    counts = df["label"].value_counts().sort_index().to_dict()
    n_subj = df["subject_id"].nunique() if "subject_id" in df.columns else -1
    subj_str = f", subjects={n_subj}" if n_subj >= 0 else ""
    return f"{name}: n={len(df)}{subj_str}, classes={counts}"


class PadToSquare:
    """
    Pads a rectangular PIL image symmetrically to a square with constant fill (default 0)
    so resizing does not stretch anatomical structures like the entorhinal cortex.
    """

    def __init__(self, fill=0):
        self.fill = fill

    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img
        side = max(w, h)
        pad_left = (side - w) // 2
        pad_top = (side - h) // 2
        pad_right = side - w - pad_left
        pad_bottom = side - h - pad_top
        return ImageOps.expand(
            img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=self.fill
        )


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
    def __init__(
        self,
        dataframe,
        transform=None,
        return_aux=False,
        cache_images=False,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.return_aux = return_aux
        self.cache_images = cache_images
        self._cache = {}

        if self.cache_images:
            for path in self.df["image_path"].unique():
                with Image.open(path) as im:
                    self._cache[path] = im.convert("RGB").crop(config.CROP_BOX)

    def __len__(self):
        return len(self.df)

    def _load_cropped(self, path):
        if self.cache_images and path in self._cache:
            return self._cache[path]
        with Image.open(path) as im:
            return im.convert("RGB").crop(config.CROP_BOX)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self._load_cropped(row["image_path"])

        w, h = img.size
        mid_x = w // 2

        # Symmetric width crops for odd-width boxes (e.g., 369 -> both 184px wide)
        if row["side"] == "R":
            hemi_img = img.crop((0, 0, mid_x, h))
        else:
            hemi_img = ImageOps.mirror(img.crop((w - mid_x, 0, w, h)))

        if self.transform:
            hemi_img = self.transform(hemi_img)

        label = torch.tensor(int(row["label"]), dtype=torch.long)

        if not self.return_aux:
            return hemi_img, label, row["side"], row["File"]

        aux = {
            "mta": torch.tensor(int(row.get("mta_label", -1)), dtype=torch.long),
            "gca": torch.tensor(int(row.get("gca_label", -1)), dtype=torch.long),
            "pa": torch.tensor(int(row.get("pa_label", -1)), dtype=torch.long),
            "meta": torch.tensor(
                [float(row.get("side_id", 0.0)), float(row.get("slice_norm", 0.5))],
                dtype=torch.float32,
            ),
        }
        return hemi_img, label, row["side"], row["File"], aux

def prepare_full_slice_df(df, label_agg="max"):
    """
    Prepares 1 row per scan (no hemisphere splitting) with side='FULL'
    and a single combined label from ERICA_RIGHT and ERICA_LEFT.
    """
    out = df.copy().reset_index(drop=True)
    out["side"] = "FULL"
    out["side_id"] = 0.5

    if label_agg == "max":
        out["label"] = out[["ERICA_RIGHT", "ERICA_LEFT"]].max(axis=1).astype(int)
    elif label_agg == "min":
        out["label"] = out[["ERICA_RIGHT", "ERICA_LEFT"]].min(axis=1).astype(int)
    elif label_agg == "mean":
        out["label"] = (
            out[["ERICA_RIGHT", "ERICA_LEFT"]].mean(axis=1).round().astype(int)
        )
    else:
        raise ValueError(f"Unsupported label_agg: {label_agg!r}. Use 'max', 'min', or 'mean'.")

    out["mta_label"] = out[["MTA_RIGHT", "MTA_LEFT"]].max(axis=1).astype(int)
    out["gca_label"] = out["GCA"].astype(int)
    out["pa_label"] = out["PA"].astype(int)
    return out


class BrainFullSliceDataset(Dataset):
    """Loads full brain slices without splitting into L/R hemispheres or mirroring."""

    def __init__(
        self,
        dataframe,
        transform=None,
        return_aux=False,
        cache_images=False,
        use_crop_box=True,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.return_aux = return_aux
        self.cache_images = cache_images
        self.use_crop_box = use_crop_box
        self._cache = {}

        if self.cache_images:
            for path in self.df["image_path"].unique():
                self._cache[path] = self._open_image(path)

    def _open_image(self, path):
        with Image.open(path) as im:
            img = im.convert("RGB")
            return img.crop(config.CROP_BOX) if self.use_crop_box else img

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["image_path"]
        img = self._cache[path] if (self.cache_images and path in self._cache) else self._open_image(path)

        if self.transform:
            img = self.transform(img)

        label = torch.tensor(int(row["label"]), dtype=torch.long)

        if not self.return_aux:
            return img, label, row["side"], row["File"]

        aux = {
            "mta": torch.tensor(int(row.get("mta_label", -1)), dtype=torch.long),
            "gca": torch.tensor(int(row.get("gca_label", -1)), dtype=torch.long),
            "pa": torch.tensor(int(row.get("pa_label", -1)), dtype=torch.long),
            "meta": torch.tensor(
                [float(row.get("side_id", 0.5)), float(row.get("slice_norm", 0.5))],
                dtype=torch.float32,
            ),
        }
        return img, label, row["side"], row["File"], aux


def get_transforms(backbone="radimagenet_resnet50", pad_to_square=None):
    if pad_to_square is None:
        pad_to_square = config.PAD_TO_SQUARE
    target_size = (config.IMG_SIZE, config.IMG_SIZE)

    if backbone in ("biomedclip", "biomedclip_zeroshot", "clip_openai", "clip_openai_zeroshot"):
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

    geom_prefix = [PadToSquare(fill=0)] if pad_to_square else []

    # ForegroundGaussianNoise and RandomGamma are applied BEFORE norm_step
    # while background pixels are strictly ~0.0 in [0, 1] range.
    train_tfms = transforms.Compose(
        geom_prefix
        + [
            transforms.Resize(target_size),
            transforms.RandomAffine(
                degrees=8,
                translate=(0.04, 0.04),
                scale=(0.95, 1.05),
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.25
            ),
            transforms.ToTensor(),
            RandomGamma(gamma_range=(0.85, 1.15), p=0.5),
            ForegroundGaussianNoise(std=0.02, p=0.5),
            norm_step,
        ]
    )

    val_tfms = transforms.Compose(
        geom_prefix
        + [
            transforms.Resize(target_size),
            transforms.ToTensor(),
            norm_step,
        ]
    )

    return train_tfms, val_tfms


def stratified_group_holdout(full_df, test_size=0.15, seed=None):
    seed = config.RANDOM_SEED if seed is None else seed
    n_splits = max(2, round(1.0 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strat_col = "strat_key" if "strat_key" in full_df.columns else "min_stage"
    train_idx, test_idx = next(
        sgkf.split(full_df, y=full_df[strat_col], groups=full_df["subject_id"])
    )
    return (
        full_df.iloc[train_idx].reset_index(drop=True),
        full_df.iloc[test_idx].reset_index(drop=True),
    )


def _make_loader(
    dataset,
    batch_size,
    shuffle,
    num_workers=0,
    seed=None,
):
    use_pin = torch.cuda.is_available()
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": use_pin,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["worker_init_fn"] = make_worker_init_fn(
            config.RANDOM_SEED if seed is None else seed
        )
    if shuffle and seed is not None:
        g = torch.Generator()
        g.manual_seed(seed)
        kwargs["generator"] = g
    return DataLoader(dataset, **kwargs)


def get_train_test_dataloaders(
    test_size=0.15,
    backbone="radimagenet_resnet50",
    oversample=False,
    pad_to_square=None,
    return_aux=False,
    cache_images=False,
    batch_size=None,
    num_workers=None,
    seed=None,
):
    seed = config.RANDOM_SEED if seed is None else seed
    bs = config.BATCH_SIZE if batch_size is None else batch_size
    nw = config.NUM_WORKERS if num_workers is None else num_workers

    full_df = load_matched_records(n_splits=max(2, round(1.0 / test_size)))
    train_tfms, val_tfms = get_transforms(backbone=backbone, pad_to_square=pad_to_square)

    raw_train_df, raw_test_df = stratified_group_holdout(full_df, test_size=test_size, seed=seed)
    train_df = expand_hemispheres(raw_train_df)
    test_df = expand_hemispheres(raw_test_df)

    if oversample:
        before_counts = train_df["label"].value_counts().sort_index().to_dict()
        train_df = oversample_to_max_class(train_df, seed=seed)
        after_counts = train_df["label"].value_counts().sort_index().to_dict()
        print(f"Oversampled Train Class Counts: {before_counts} -> {after_counts}")

    print(
        f"{summarize_dataframe(train_df, 'Train')} | "
        f"{summarize_dataframe(test_df, 'Test')}"
    )

    train_loader = _make_loader(
        BrainHemisphereDataset(train_df, train_tfms, return_aux=return_aux, cache_images=cache_images),
        batch_size=bs,
        shuffle=True,
        num_workers=nw,
        seed=seed,
    )
    test_loader = _make_loader(
        BrainHemisphereDataset(test_df, val_tfms, return_aux=return_aux, cache_images=cache_images),
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        seed=seed,
    )
    return train_loader, test_loader


def get_kfold_dataloaders(
    n_splits=5,
    test_size=0.15,
    backbone="radimagenet_resnet50",
    oversample=False,
    pad_to_square=None,
    return_aux=False,
    cache_images=False,
    batch_size=None,
    num_workers=None,
    seed=None,
):
    seed = config.RANDOM_SEED if seed is None else seed
    bs = config.BATCH_SIZE if batch_size is None else batch_size
    nw = config.NUM_WORKERS if num_workers is None else num_workers

    full_df = load_matched_records(n_splits=n_splits)
    train_tfms, val_tfms = get_transforms(backbone=backbone, pad_to_square=pad_to_square)

    train_val_df, raw_test_df = stratified_group_holdout(full_df, test_size=test_size, seed=seed)
    test_df = expand_hemispheres(raw_test_df)
    print(f"Held-out {summarize_dataframe(test_df, 'Test')}")

    test_loader = _make_loader(
        BrainHemisphereDataset(test_df, val_tfms, return_aux=return_aux, cache_images=cache_images),
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        seed=seed,
    )

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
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
            raw_train_df = oversample_to_max_class(raw_train_df, seed=seed + fold)
            after_counts = raw_train_df["label"].value_counts().sort_index().to_dict()
            print(
                f"Fold {fold}: Oversampled Train {before_counts} -> {after_counts} "
                f"(Total={len(raw_train_df)}) | {summarize_dataframe(val_df, 'Val')}"
            )
        else:
            print(
                f"Fold {fold}: {summarize_dataframe(raw_train_df, 'Train')} | "
                f"{summarize_dataframe(val_df, 'Val')}"
            )

        train_loader = _make_loader(
            BrainHemisphereDataset(
                raw_train_df, train_tfms, return_aux=return_aux, cache_images=cache_images
            ),
            batch_size=bs,
            shuffle=True,
            num_workers=nw,
            seed=seed + fold,
        )
        val_loader = _make_loader(
            BrainHemisphereDataset(
                val_df, val_tfms, return_aux=return_aux, cache_images=cache_images
            ),
            batch_size=bs,
            shuffle=False,
            num_workers=nw,
            seed=seed + fold,
        )
        folds.append((fold, train_loader, val_loader))

    return folds, test_loader


def get_test_dataloader(
    backbone="radimagenet_resnet50",
    csv_path=None,
    images_dir=None,
    holdout_only=False,
    test_size=0.15,
    pad_to_square=None,
    return_aux=False,
    cache_images=False,
    batch_size=None,
    num_workers=None,
    seed=None,
    strict_filename_match=True,
    verbose=True,
    full_slice=False,
    label_agg="max",
    use_crop_box=True,
):
    seed = config.RANDOM_SEED if seed is None else seed
    bs = config.BATCH_SIZE if batch_size is None else batch_size
    nw = config.NUM_WORKERS if num_workers is None else num_workers
    n_splits = max(2, round(1.0 / test_size)) if holdout_only else 5

    full_df = load_matched_records(
        csv_path=csv_path,
        images_dir=images_dir,
        n_splits=n_splits,
        strict_filename_match=strict_filename_match,
        verbose=verbose,
    )
    eval_df = (
        stratified_group_holdout(full_df, test_size=test_size, seed=seed)[1]
        if holdout_only
        else full_df
    )

    _, val_tfms = get_transforms(backbone=backbone, pad_to_square=pad_to_square)

    if full_slice:
        test_df = prepare_full_slice_df(eval_df, label_agg=label_agg)
        dataset = BrainFullSliceDataset(
            test_df,
            transform=val_tfms,
            return_aux=return_aux,
            cache_images=cache_images,
            use_crop_box=use_crop_box,
        )
    else:
        test_df = expand_hemispheres(eval_df)
        dataset = BrainHemisphereDataset(
            test_df,
            transform=val_tfms,
            return_aux=return_aux,
            cache_images=cache_images,
        )

    if verbose:
        mode = "Full-Slice" if full_slice else "Hemisphere"
        split_name = f"Held-out {mode} Test" if holdout_only else f"Full Internal {mode} Test"
        print(summarize_dataframe(test_df, split_name))

    return _make_loader(
        dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=nw,
        seed=seed,
    )

