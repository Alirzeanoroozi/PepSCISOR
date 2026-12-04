import torch
from tqdm import tqdm

from src.pep_scisor import get_text, PepSCISOR

path = "checkpoints/SCISOR_U90_S.ckpt" # "checkpoints/SCISOR_U90_S.ckpt" or "checkpoints/SCISOR_U90_L.ckpt"
batch_size = 32
n_samples = 128
sample_lengths = 20
num_steps = 10
temperature = 1
K = 0
r = 1
save_file_path = f"sampled_sequences_n{num_steps}_t{temperature}_K{K}_r{r}.fasta"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = PepSCISOR.load_from_checkpoint(path)
model.to(device)
model.eval()

sampled_sequences = []
for i in tqdm(range(0, n_samples, batch_size)):
    last_text, _ = get_text(model, batch_size, sample_lengths + 2, num_steps, temperature, K, r)
    sequences = [s.replace("<cls>", "").replace("<eos>", "").replace("<pad>", "") for s in last_text]
    sampled_sequences.extend(sequences)

padding = len(str(len(sampled_sequences)))  # Number of digits needed
with open(save_file_path, "w") as fasta_file:
    for i, seq in enumerate(sampled_sequences):
        fasta_file.write(f">{str(i).zfill(padding)}\n{seq}\n")
