from collections import Counter
import pandas as pd
import torch
from transformers import AutoTokenizer

def main():
    tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    vocab = tokenizer.get_vocab()
    vocab_size = len(tokenizer.get_vocab())

    aa_to_id = {aa: tokenizer.convert_tokens_to_ids(aa) for aa in vocab}
    aa_token_ids = list(aa_to_id.values())

    df = pd.read_csv("data/train.csv")
    counts = Counter()
    n_seqs = 0
    for col in ["binder", "receptor"]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in csv file")
        for seq in df[col].dropna().astype(str):
            counts.update(ch for ch in seq if ch in aa_to_id)
            n_seqs += 1

    total = sum(counts.values())
    if total == 0:
        raise RuntimeError("No amino-acid tokens counted; check train CSV / columns.")

    p0 = torch.zeros(vocab_size, dtype=torch.float32)
    for aa, tid in aa_to_id.items():
        p0[tid] = counts[aa] / total

    torch.save(p0, "data/p0.pt")

    print(f"Counted {total} AA tokens from {n_seqs} sequences.")
    print(f"Vocab size: {vocab_size}, p0 sum: {float(p0.sum()):.6f}")
    print(f"Saved stationary distribution to data/p0.pt")
    for tid in aa_token_ids:
        tok = tokenizer.convert_ids_to_tokens(tid)
        print(f"  {tok} ({tid}): {float(p0[tid]):.6f}")

if __name__ == "__main__":
    main()
