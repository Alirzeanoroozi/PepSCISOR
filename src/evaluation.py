import torch

@torch.no_grad()
def estimate_nll_bound(model, x, target_cond, n_elbo_samples):
    """Mean per-sequence NLL bound over the batch, in nats.

    Both `model.forward` and `get_kl_t1` already reduce over the batch, so this
    is a batch mean and not a per-sequence value.
    """
    denoising = 0.0
    for _ in range(n_elbo_samples):
        # Each call draws a fresh t, S and x_t, so this averages the Monte-Carlo
        # estimate of the time integral rather than re-scoring one noise sample.
        denoising += float(model(x, target_emb)[0])
    denoising /= n_elbo_samples

    prior = float(model.get_kl_t1(x))
    return prior + denoising

@torch.no_grad()
def evaluate_perplexity(model: ShorteningSCUD, dataloader: DataLoader, device: torch.device, n_elbo_samples: int = 10) -> dict[str, float]:
    total_nll = 0.0
    total_tokens = 0
    n_sequences = 0

    for batch in tqdm(dataloader, desc="ELBO / perplexity"):
        x, _, _, _, _, target_emb = unpack_batch(batch)
        # Cached as int8 to keep the preprocessed batches small; the embedding
        # lookup needs an integer dtype it can index with.
        x = x.to(device).long()
        target_emb = target_emb.to(device)

        mean_nll = estimate_nll_bound(model, x, target_emb, n_elbo_samples)
        # Exclude the cls/eos sentinels so perplexity is per residue.
        toks = (x != model.pad_token_id).sum(dim=1) - 2

        total_nll += mean_nll * x.shape[0]
        total_tokens += int(toks.sum().item())
        n_sequences += x.shape[0]

    mean_nll_per_token = total_nll / total_tokens if total_tokens > 0 else 0.0

    return {
        "perplexity": math.exp(mean_nll_per_token),
        "mean_nll_per_token": mean_nll_per_token,
        "mean_elbo_per_token": -mean_nll_per_token,
        "total_nll": total_nll,
        "total_tokens": float(total_tokens),
        "n_sequences": float(n_sequences),
        "n_elbo_samples": float(n_elbo_samples),
    }

def save_perplexity_csv(path: str, row: dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fieldnames = list(row.keys())
    rows: list[dict[str, object]] = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(dict.fromkeys([*reader.fieldnames, *fieldnames]))
            for existing in reader:
                if existing.get("ckpt") != str(row["ckpt"]):
                    rows.append(existing)
    rows.append({k: row.get(k, "") for k in fieldnames})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)