import os
import random
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
import pandas as pd
import tqdm

class PPBindersDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.df = self.df.sample(frac=1).reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        target = str(row["receptor"])
        peptide = str(row["binder"])
        return peptide, target

def preprocess_and_save_batches(model, save_dir, batch_size, num_train_batches=50, num_test_batches=10):
    for split in ["train", "test"]:
        print(f"Preparing {split} dataloader...")
        dataset = PPBindersDataset(f"data/{split}.csv")
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        os.makedirs(save_dir + f"/{split}", exist_ok=True)
        for i, batch in tqdm.tqdm(enumerate(dataloader)):
            processed = model.process(batch)
            torch.save(processed, os.path.join(save_dir + f"/{split}", f"batch_{i:06d}.pt"))
            if split == "train" and i == num_train_batches:
                break
            elif split == "test" and i == num_test_batches:
                break

class ProcessedBatchDataset(Dataset):
    def __init__(self, data_dir, batch_size=64, original_batch_size=256, pad_token_id=1, shuffle=False):
        self.data_dir = data_dir
        self.batch_size = original_batch_size
        self.sub_batch_size = batch_size
        self.sub_batch_ratio = int(self.batch_size / self.sub_batch_size)
        self.pad_token_id = pad_token_id

        self.file_list = sorted([f for f in os.listdir(data_dir) if f.endswith(".pt")])
        self.file_paths = [os.path.join(data_dir, f) for f in self.file_list]
        if shuffle:
            random.shuffle(self.file_paths)

    def __len__(self):
        return len(self.file_paths) * self.sub_batch_ratio

    def trim_sub_batch(self, sub_batch):
        """Drop columns that are fully padding"""
        x, t, S, x_t, log_alignments, target_conditioning = sub_batch

        x_full_dims = (x != self.pad_token_id).any(dim=0)
        x = x[:, x_full_dims]

        x_t_full_dims = (x_t != self.pad_token_id).any(dim=0)
        x_t = x_t[:, x_t_full_dims]
        log_alignments = log_alignments[:, x_t_full_dims]

        return x, t, S, x_t, log_alignments, target_conditioning

    def __getitem__(self, idx):
        batch_idx = idx // self.sub_batch_ratio
        sub_batch_idx = idx % self.sub_batch_ratio
        full_batch = torch.load(self.file_paths[batch_idx], map_location="cpu")
        start_idx = self.sub_batch_size * sub_batch_idx
        sub_batch = [item[start_idx : start_idx + self.sub_batch_size].cpu() for item in full_batch]
        return self.trim_sub_batch(sub_batch)

class ProcessedBatchTestDataset(ProcessedBatchDataset):
    def __init__(
        self,
        data_dir,
        batch_size=64,
        original_batch_size=256,
        pad_token_id=1,
        shuffle=False,
        max_epochs=10,
    ):
        super().__init__(data_dir, batch_size, original_batch_size, pad_token_id, shuffle=shuffle)
        if "epoch_" in self.file_list[0]:
            self.file_paths = [
                os.path.join(data_dir, f)
                for f in self.file_list
                if int(f.split("epoch_")[1][:2]) < max_epochs
            ]
        else:
            self.file_paths = [os.path.join(data_dir, f) for f in self.file_list]

def get_processed_test_dataloader(data_dir, batch_size=64, num_workers=0, shuffle=False, pad_token_id=1, max_epochs=10):
    dataset = ProcessedBatchTestDataset(
        data_dir,
        batch_size,
        pad_token_id=pad_token_id,
        shuffle=shuffle,
        max_epochs=max_epochs,
    )
    if dist.is_available() and dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=False, drop_last=False)
    else:
        sampler = None
    return DataLoader(
        dataset,
        batch_size=None,  # Already batched into smaller sub-batches
        num_workers=num_workers,
        shuffle=False,
        sampler=sampler,
        pin_memory=True,
        persistent_workers=True,
    )

def get_processed_dataloader(data_dir, batch_size=64, num_workers=0, shuffle=False, pad_token_id=1):
    dataset = ProcessedBatchDataset(data_dir, batch_size, pad_token_id=pad_token_id, shuffle=shuffle)
    if dist.is_available() and dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
    else:
        sampler = None
    return DataLoader(
        dataset,
        batch_size=None,  # Already batched into smaller sub-batches
        num_workers=num_workers,
        shuffle=False,
        sampler=sampler,
        pin_memory=True,
        persistent_workers=True,
    )

def get_dataloaders(cfg):
    train_dataloader = get_processed_dataloader(
        cfg.data.train_path,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=cfg.train.shuffle_train if "shuffle_train" in cfg.train else False,
        pad_token_id=cfg.train.pad_token_id,
    )
    test_dataloader = get_processed_test_dataloader(
        cfg.data.valid_path,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=cfg.train.shuffle_valid if "shuffle_valid" in cfg.train else False,
        pad_token_id=cfg.train.pad_token_id,
        max_epochs=cfg.train.n_val_epochs if "n_val_epochs" in cfg.train else 1,
    )

    return train_dataloader, test_dataloader
