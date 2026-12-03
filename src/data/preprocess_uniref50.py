import os

import torch
import tqdm
from torch.utils.data import DataLoader, Dataset

class PPBindersDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        self.df = self.df.sample(frac=1).reset_index(drop=True)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        target = str(row["receptor"])
        binder = str(row["binder"])
        return target, binder

num_train_batches = 50
num_test_batches = 10

batch_size = 256
save_dir = "data/uniref50_processed"
seed = 0



bp = BatchProcessor()
bp.p0 = torch.load("p0.pt")

print("Preparing train dataloader...")
dataset = UniRefDataset("data/uniref50/", "train", structure=False, max_len=10000)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

os.makedirs(save_dir, exist_ok=True)
for i, batch in tqdm.tqdm(enumerate(dataloader)):
    processed = bp.process(batch)
    torch.save(processed, os.path.join(save_dir, f"batch_{i:06d}.pt"))
    if i == num_train_batches:
        break

print("Preparing test dataloader...")
dataset = UniRefDataset("data/uniref50/", "test", structure=False, max_len=10000)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
save_dir = save_dir + "_test"
os.makedirs(save_dir, exist_ok=True)
for i, batch in tqdm.tqdm(enumerate(dataloader)):
    processed = bp.process(batch)
    torch.save(processed, os.path.join(save_dir, f"batch_{i:06d}.pt"))
    if i == num_test_batches:
        break
