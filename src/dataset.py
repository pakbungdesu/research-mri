import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from src import config


def prepare_dataframes(val_size, test_size):
    '''Prepares the training, validation, and test dataframes by reading the CSV file and splitting the data.
    args:
        val_size (float): The proportion of the training data to use for validation.
        test_size (float): The proportion of the entire dataset to use for testing.
    returns:
        train_df (pd.DataFrame): The training dataframe.
        val_df (pd.DataFrame): The validation dataframe.
        test_df (pd.DataFrame): The test dataframe.
    '''

    df = pd.read_csv(config.CSV_PATH).dropna(axis=1, how="all")
    label_map = df.set_index("File").to_dict(orient="index")

    records = []
    for img_path in config.IMAGES_DIR.rglob("*.png"):
        scan_id = img_path.parent.name
        if scan_id in label_map:
            row = label_map[scan_id].copy()
            row["File"] = scan_id
            row["image_path"] = str(img_path)
            row["subject_id"] = scan_id.split("_")[0]
            records.append(row)

    full_df = pd.DataFrame(records)

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config.RANDOM_SEED)
    train_val_idx, test_idx = next(gss_test.split(full_df, groups=full_df["subject_id"]))
    train_val_df = full_df.iloc[train_val_idx].reset_index(drop=True)
    test_df = full_df.iloc[test_idx].reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=config.RANDOM_SEED)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["subject_id"]))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    return train_df, val_df, test_df


class BrainMRIDataset(Dataset):
    '''Custom PyTorch Dataset for loading brain MRI images and their corresponding labels.
    args:
        Dataset (pd.DataFrame): A dataframe containing image paths and labels.
    returns:
        Images and labels for each sample in the dataset.
    '''
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        '''Returns the number of samples in the dataset.'''
        return len(self.df)

    def __getitem__(self, idx):
        '''Returns a single sample from the dataset at the given index.'''
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB").crop(config.CROP_BOX)

        if self.transform:
            img = self.transform(img)

        labels = {
            "erica_r": torch.tensor(int(row["ERICA_RIGHT"]), dtype=torch.long),
            "erica_l": torch.tensor(int(row["ERICA_LEFT"]), dtype=torch.long),
        }
        return img, labels


def get_dataloaders(val_size, test_size):
    '''Prepares the training, validation, and test dataloaders.
    args:
        val_size (float): The proportion of the training data to use for validation.
        test_size (float): The proportion of the entire dataset to use for testing.
    returns:
        train_loader (DataLoader): The training dataloader.
        val_loader (DataLoader): The validation dataloader.
        test_loader (DataLoader): The test dataloader.
    '''
    
    train_df, val_df, test_df = prepare_dataframes(val_size=val_size, test_size=test_size)

    train_tfms = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_tfms = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(
        BrainMRIDataset(train_df, train_tfms), batch_size=config.BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        BrainMRIDataset(val_df, val_tfms), batch_size=config.BATCH_SIZE, shuffle=False
    )
    test_loader = DataLoader(
        BrainMRIDataset(test_df, val_tfms), batch_size=config.BATCH_SIZE, shuffle=False
    )
    return train_loader, val_loader, test_loader