import tempfile
import numpy as np
import pytorch_lightning as pl
import torch
import wandb
from PIL import Image
from pytorch_lightning.utilities import rank_zero_only
from torch.optim.lr_scheduler import LambdaLR
from torchvision.utils import make_grid
import torch
import torch.nn.functional as F
from torch.amp import autocast
import math
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from src.alignments import get_deletion_log_alignments, log_ali
from src.utils import kls_probs, kls_probs_both
from src.faesm import FAESM_Base

def get_gif(sample_x, sample_a, model, gen_trans_step, batch_size):
    # save images
    samples = torch.multinomial(
        model.p0, num_samples=batch_size * sample_x.shape[1:].numel(), replacement=True
    )
    init_noise = samples.reshape((batch_size,) + sample_x.shape[1:]).to(sample_x.device)
    if sample_a is not None:
        attn_mask = sample_a.repeat(batch_size, *[1] * (sample_a.dim() - 1))
    else:
        attn_mask = None
    images = model.sample_sequence(
        init_noise,
        attn_mask,
        stride=3,
        n_T=gen_trans_step,
    )
    if images is not None:
        # image sequences to gif
        gif = []
        for image in images:
            x_as_image = make_grid(image.float() / (model.num_classes - 1), nrow=2)
            img = x_as_image.permute(1, 2, 0).cpu().numpy()
            img = (img * 255).astype(np.uint8)
            gif.append(Image.fromarray(img))

        with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as temp_file:
            gif[0].save(
                temp_file.name,
                format="GIF",
                save_all=True,
                append_images=gif[1:],
                duration=100,
                loop=0,
            )
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file_img:
            last_img = gif[-1]
            last_img.save(temp_file_img)
        return temp_file.name, temp_file_img.name
    else:
        return None, None

def get_text(sample_x, sample_a, model, gen_trans_step, batch_size, tokenizer, temperature=1, K=0, r=1):
    if gen_trans_step == 0:
        return None, None
    print("Sampling sequences...")

    init_noise = (
        torch.multinomial(model.p0, batch_size * sample_x.shape[1], replacement=True)
        .reshape(batch_size, sample_x.shape[1])
        .to(sample_x.device)
    )
    init_noise[sample_x == model.tokenizer.pad_token_id] = model.tokenizer.pad_token_id
    init_noise[sample_x == model.tokenizer.cls_token_id] = model.tokenizer.cls_token_id
    init_noise[sample_x == model.tokenizer.eos_token_id] = model.tokenizer.eos_token_id
    if sample_a is not None:
        attn_mask = sample_a.repeat(batch_size, *[1] * (sample_a.dim() - 1))
    else:
        attn_mask = None
    tokens = model.sample_sequence(
        init_noise, attn_mask, n_T=gen_trans_step, temperature=temperature, K=K, r=r
    )
    if tokens is not None:
        tokenizer.decode(tokens[0][0]).replace(" ", "")
        full = [[tokenizer.decode(s).replace(" ", "") for s in t] for t in tokens]
        return full[-1], full
    else:
        return None, None

# def sample_n_transitions_cont(log_alpha, batch_size, times):
#     times = times.reshape(-1)
#     log_alpha_t = log_alpha(times).reshape(1, -1).repeat(batch_size, 1)
#     transitions = torch.poisson(-log_alpha_t)
#     return transitions

class PepSCISOR(pl.LightningModule):
    def __init__(self, x0_model_class, nn_params, num_classes: int = 10, forward_kwargs={}, schedule_type="cos", gamma=0, t_max=0.999, lr=1e-3, gen_trans_step=1000, n_gen_images=4, grad_clip_val=1, weight_decay=0, seed=0, n_stat_samples=2e6, tokenizer=None, T=0.9, alpha_rate=1.1, device="cuda", max_len=1024, fixed_t=True, **kwargs):
        super().__init__()
        self.save_hyperparameters(ignore=["tokenizer"])
        self.lr = lr
        self.grad_clip_val = grad_clip_val
        self.weight_decay = weight_decay
        # logging
        self.sample_x = None
        self.validation_step_outputs = []
        self.gen_trans_step = gen_trans_step
        self.n_gen_images = n_gen_images
        self.n_stat_samples = n_stat_samples
        self.tokenizer = tokenizer

        self.warmup_steps = getattr(self.hparams, "lr_warmup", 0)
        # Precalculate betas, define model_predict, p_sample
        self.save_hyperparameters(ignore=["x0_model_class"])
        self.hparams.update(x0_model_class=x0_model_class.__name__)
        self.x0_model = x0_model_class(**nn_params)
        self.num_classes = num_classes
        self.t_max = t_max
        self.pad_token_id = (forward_kwargs["pad_token_id"] if "pad_token_id" in forward_kwargs else -1)
        self.choices = torch.tensor(forward_kwargs["choices"])
        self.batch_strategy = (forward_kwargs["batch_strategy"] if "batch_strategy" in forward_kwargs else None)
        self.n_gen_images = (forward_kwargs["n_gen_samples"] if "n_gen_samples" in forward_kwargs else None)
        self.window_size = (forward_kwargs["window_size"] if "window_size" in forward_kwargs else None)
        self.alpha_rate = (forward_kwargs["alpha_rate"] if "alpha_rate" in forward_kwargs else 1)
        self.structured_forward_process = (forward_kwargs["structured"] if "structured" in forward_kwargs else False)
        self.rao_blackwellize = (forward_kwargs["rao_blackwellize"] if "rao_blackwellize" in forward_kwargs else False)
        
        self.t_max = T
        self.fixed_t = fixed_t
        rate = 1 / alpha_rate
        self.alpha = lambda t: (1 - t) ** rate
        self.beta = lambda t: rate / (1 - t)
        # self.device = device
        self.max_len = max_len

        self.tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
        self.pad_token_id = self.tokenizer.pad_token_id
        self.num_classes = len(self.tokenizer.get_vocab())
        self.choices = list(range(4, 24))
        
        self.p0 = torch.load("data/p0.pt")
    
    def q_posterior_log_probs(self, x_0, x_t):
        log_alignments = get_deletion_log_alignments(x_0, x_t, pad_id=self.pad_token_id)[0]
        log_alignments_sum = torch.logsumexp(log_alignments, dim=1, keepdims=True)
        log_probs = log_alignments - log_alignments_sum
        return log_probs

    def forward_preprocessed(self, x, t, S, x_t, log_alignments):
        log_alignments_sum = torch.logsumexp(log_alignments, dim=1, keepdims=True)
        true_q_posterior_log_probs = log_alignments - log_alignments_sum
        true_q_posterior_probs = torch.nan_to_num(true_q_posterior_log_probs.exp(), 0)

        if self.window_size is not None and x_t.shape[1] > self.window_size:
            full_probs = self.predict_with_windows(x_t, t, S)
            kl = kls_probs_both(true_q_posterior_probs, full_probs)
        else:
            pred_q_posterior_logits = self.model_predict(x_t, t, None, S)
            kl = kls_probs(true_q_posterior_probs, pred_q_posterior_logits)

        weight = self.beta(t) / (1 - self.alpha(t))

        Ls = (x != self.pad_token_id).sum(dim=1) - 2
        weight *= 1 - self.alpha(t) ** (Ls + 1)

        vb_loss = (S * kl * weight).mean() * self.t_max

        return vb_loss, {
            "vb_loss": vb_loss.detach().item(),
            "t": t.mean(),
            "x_t_length": x_t.shape[-1] - 2,
            "x_0_length": (x != self.pad_token_id).sum(dim=1).float().mean() - 2,
        }

    def forward(self, x, attn_mask=None):
        t, S, x_t = self.sample_point(x, attn_mask)
        b, l = x_t.shape

        true_q_posterior_log_probs = self.q_posterior_log_probs(x, x_t)
        true_q_posterior_probs = torch.nan_to_num(true_q_posterior_log_probs.exp(), 0)

        if self.window_size is not None and l > self.window_size:
            full_probs = self.predict_with_windows(x_t, t, S)
            kl = kls_probs_both(true_q_posterior_probs, full_probs)
        else:
            pred_q_posterior_logits = self.model_predict(x_t, t, attn_mask, S)
            kl = kls_probs(true_q_posterior_probs, pred_q_posterior_logits)

        weight = self.beta(t) / (1 - self.alpha(t))

        if self.rao_blackwellize:
            Ls = (x != self.pad_token_id).sum(dim=1) - 2
            weight *= 1 - self.alpha(t) ** (Ls + 1)

        vb_loss = (S * kl * weight).mean() * self.t_max

        return vb_loss, {
            "vb_loss": vb_loss.detach().item(),
            "t": t.mean(),
            "x_t_length": x_t.shape[-1] - 2,
            "x_0_length": (x != self.pad_token_id).sum(dim=1).float().mean() - 2,
        }

    def model_predict(self, x_t, t, attn_mask, S=None):
        attn_mask = (x_t != self.pad_token_id).int()
        with autocast("cuda", dtype=torch.bfloat16):
            preds = self.x0_model(x_t, t, attn_mask, S)
        return preds.to(torch.float32)

    def predict_with_windows(self, x_t, t, S):
        rows = torch.arange(x_t.size(0), device=x_t.device).unsqueeze(1)
        cols = self.get_window_indices(x_t)

        model_preds = self.model_predict(x_t[rows, cols], t, None, S)
        model_pred_probs = F.softmax(model_preds, dim=-1)

        full_lengths = (x_t != self.pad_token_id).sum(dim=1).unsqueeze(1) - 2
        full_probs = torch.ones(x_t.shape, device=x_t.device) / full_lengths
        full_probs[rows, cols] = model_pred_probs * self.window_size / full_lengths
        full_probs[
            (x_t == self.pad_token_id)
            | (x_t == self.tokenizer.cls_token_id)
            | (x_t == self.tokenizer.eos_token_id)
        ] = 0
        full_probs = full_probs / full_probs.sum(dim=1, keepdims=True)
        return full_probs

    def p_sample(self, x, t, attn_mask, S, num_dels, temperature=1):
        if num_dels.sum() == 0:
            return x, []
        b, l = x.shape
        if self.window_size is not None and l > self.window_size:
            model_probs = self.predict_with_windows(x, t, S)
        else:
            model_logits = self.model_predict(x, t, attn_mask, S)
            model_probs = torch.softmax(model_logits, dim=-1)
        model_probs = (
            model_probs
            * (x != self.pad_token_id)
            * (x != self.tokenizer.cls_token_id)
            * (x != self.tokenizer.eos_token_id)
        )

        old_lengths = (x != self.pad_token_id).sum(dim=1)
        new_lengths = l - num_dels

        out = (
            torch.ones((b, int(new_lengths.max())), dtype=torch.int, device=x.device)
            * self.pad_token_id
        )
        deleted_indices = []
        for i in range(b):
            if num_dels[i] > 0:
                if temperature == 0.0:
                    sampled_indices = torch.topk(
                        model_probs[i], int(num_dels[i]), dim=-1
                    ).indices
                else:
                    tempered_probs = torch.softmax(
                        torch.log(model_probs[i]) / temperature, dim=-1
                    )
                    sampled_indices = torch.multinomial(
                        tempered_probs, int(num_dels[i])
                    )
                deleted_indices.append(sampled_indices.tolist())
                out[i, : int(new_lengths[i])] = x[
                    i, ~torch.isin(torch.arange(l, device=x.device), sampled_indices)
                ]
            else:
                deleted_indices.append([])
                out[i, : int(new_lengths[i])] = x[i, : int(new_lengths[i])]

        max_new_len = int(max(old_lengths - num_dels))
        result_lengths = (out != self.pad_token_id).sum(dim=1)
        if ((old_lengths - num_dels) != result_lengths).any():
            print("Deleted the wrong number of tokens!")
        return out[:, :max_new_len], deleted_indices

    def get_insertion_schedule(self, x, max_insertions=10000):
        # Get insertion times in tau space (from 0 to infinity)
        Ls = (x != self.pad_token_id).sum(dim=1)

        insertion_intervals = (
            torch.distributions.Exponential(1.0)
            .sample((x.shape[0], max_insertions))
            .to(self.device)
        )
        insertion_intervals_adj = insertion_intervals / (
            Ls[:, None] + 1 + torch.arange(max_insertions, device=self.device)[None, :]
        )  # Rate of insertions proportional to sequence length
        insertion_times_tau = torch.cumsum(insertion_intervals_adj, dim=-1)

        return insertion_times_tau

    def sample_sequence(self, x, attn_mask=None, n_T=None, temperature=1, K=0, r=1):
        if n_T == 0:
            return None

        with torch.no_grad():
            out = []
            T = self.t_max
            tau_max = self.convert_t_to_tau(T)
            insertion_times_tau = self.get_insertion_schedule(x)
            S = (insertion_times_tau <= tau_max).sum(dim=1)
            x_t = self.sample_point_given_S(x, S)

            if n_T is None:
                while S.sum() > 0:
                    dels_this_interval = (S > 0).int()
                    x_t, _ = self.p_sample(
                        x_t,
                        None,
                        attn_mask,
                        S,
                        dels_this_interval,
                        temperature=temperature,
                    )
                    S = S - dels_this_interval
                    out.append(x_t.clone())

            else:
                delta = T / n_T * (K + 1)
                for t in torch.arange(T, 0, -delta):
                    tau1, tau2 = (
                        self.convert_t_to_tau(t - delta),
                        self.convert_t_to_tau(t),
                    )
                    dels_this_interval = (
                        (tau1 < insertion_times_tau) & (insertion_times_tau <= tau2)
                    ).sum(dim=1)
                    for i in range(K):
                        n_corrector_dels = (dels_this_interval * r).int()
                        x_t = self.sample_point_given_S(x_t, n_corrector_dels)
                        x_t, _ = self.p_sample(
                            x_t,
                            t,
                            None,
                            S + n_corrector_dels,
                            n_corrector_dels,
                            temperature=temperature,
                        )
                    x_t, _ = self.p_sample(
                        x_t, t, None, S, dels_this_interval, temperature=temperature
                    )
                    S = S - dels_this_interval
                    out.append(x_t.clone())

        return out

    def shrink_sequence(self, x, S, temperature=1):
        preserved_indices = [list(range(x.shape[1]))] * x.shape[0]
        with torch.no_grad():
            while S.sum() > 0:
                dels_this_interval = (S > 0).int()
                x, deleted_indices = self.p_sample(
                    x, None, None, S, dels_this_interval, temperature=temperature
                )
                preserved_indices = [
                    l[:i] + l[i + 1 :]
                    for l, i in zip(
                        preserved_indices,
                        [d[0] if d else 10000 for d in deleted_indices],
                    )
                ]
                S = S - dels_this_interval
        return x, preserved_indices
    
    def convert_t_to_tau(self, t):
        return -math.log(self.alpha(t))

    def get_kl_t1(self, x):
        S, x_t = self.sample_point_given_t(
            x, torch.ones(x.shape[0], device=x.device) * self.t_max
        )

        Ls = (x != self.pad_token_id).sum(dim=1) - 2
        log_binom = (
            torch.lgamma(Ls + S + 1) - torch.lgamma(Ls + 1) - torch.lgamma(S + 1)
        )
        x_0_counts = F.one_hot(x, num_classes=self.num_classes).sum(dim=1)[
            :, self.choices
        ]
        b_log_pi = x_0_counts.float() @ self.p0[self.choices].log().to(
            x.device
        )
        kl_estimates = log_ali(x, x_t, self.pad_token_id) - log_binom - b_log_pi

        if self.rao_blackwellize:
            kl_estimates *= 1 - self.alpha(self.t_max) ** (Ls + 1)

        return kl_estimates.mean()

    def sample_point_given_S(self, x, S):
        Ls = (x != self.pad_token_id).sum(dim=1)
        B = x.shape[0]

        max_len = int((S + Ls).max())

        # Set up x_t with random elements
        x_t = (
            torch.multinomial(self.p0, B * max_len, replacement=True)
            .view(B, max_len)
            .to(x.device)
            .to(x.dtype)
        )
        x_t[:, 0] = self.tokenizer.cls_token_id

        # Insert original sequences from x into randomly-selected indices of x_t
        for i in range(B):
            insertion_indices = (
                1 + torch.randperm(int(S[i] + Ls[i] - 2))[: Ls[i] - 2].sort().values
            )
            x_t[i, insertion_indices] = x[i, 1 : int(Ls[i]) - 1]
            x_t[i, int(S[i] + Ls[i]) - 1] = self.tokenizer.eos_token_id
            x_t[i, int(S[i] + Ls[i]) :] = self.pad_token_id

        return x_t

    def sample_point_given_t(self, x, ts):
        Ls = (x != self.pad_token_id).sum(dim=1) - 2

        dist = torch.distributions.NegativeBinomial(Ls + 1, 1 - self.alpha(ts))
        S = dist.sample()

        if self.rao_blackwellize and (S == 0).any():
            probs = dist.log_prob(
                torch.arange(1, 21, device=x.device).unsqueeze(1)
            ).T.exp()
            cat_dist = torch.distributions.Categorical(probs[S == 0])
            new_S = cat_dist.sample().float() + 1
            S[S == 0] = new_S

        x_t = self.sample_point_given_S(x, S)
        return S, x_t

    def sample_point(self, x, attn_mask=None, rand_shape=None):
        if self.batch_strategy == "fixed_t":
            ts = (
                torch.ones(x.shape[0], device=x.device)
                * torch.rand(1, device=x.device)
                * self.t_max
            )
        else:
            ts = torch.rand(x.shape[0], device=x.device) * self.t_max
        S, x_t = self.sample_point_given_t(x, ts)
        return ts, S, x_t

    def get_window_indices(self, x_t):
        full_lengths = (x_t != self.pad_token_id).sum(dim=1).unsqueeze(1) - 2
        start = torch.rand(full_lengths.shape, device=x_t.device)
        scaling = torch.where(
            full_lengths > self.window_size, full_lengths - self.window_size, 0
        )
        start_idx = (start * scaling).floor().int() + 1
        return start_idx + torch.arange(self.window_size, device=x_t.device)

    # def sample_point(self, x, attn_mask=None, rand_shape=None):
    #     t = torch.rand(x.shape[0], device=x.device) * self.t_max
    #     S = sample_n_transitions_cont(self.log_alpha, x[0].flatten().shape[0], t)
    #     S = S.swapaxes(0, 1).reshape(*x.shape).long()
    #     x_t = self.x_t_sample(
    #         x,
    #         t,
    #         torch.rand(
    #             (*x.shape, rand_shape if rand_shape is not None else self.num_classes),
    #             device=x.device,
    #         ),
    #         S,
    #     )
    #     return t, S, x_t

    def load_state_dict(self, state_dict, strict=False):
        # Call the parent class's load_state_dict method
        missing_keys, unexpected_keys = super().load_state_dict(
            state_dict, strict=False
        )

        # Load the additional state dict variables
        for key in [
            "p0_inds",
            "p0_rank",
            "K",
            "L",
            "K_coo",
            "K_csc",
            "K_T",
            "L_T",
            "stat",
            "stationary",
        ]:
            if key in state_dict:
                setattr(self, key, state_dict[key])
                if key in unexpected_keys:
                    unexpected_keys.remove(key)

        if strict:
            error_msgs = []
            if len(unexpected_keys) > 0:
                error_msgs.append(
                    "unexpected key(s) in state_dict: {}. ".format(
                        ", ".join('"{}"'.format(k) for k in unexpected_keys)
                    )
                )
            if len(missing_keys) > 0:
                error_msgs.append(
                    "missing key(s) in state_dict: {}. ".format(
                        ", ".join('"{}"'.format(k) for k in missing_keys)
                    )
                )

            if len(error_msgs) > 0:
                raise RuntimeError(
                    "Error(s) in loading state_dict for {}:\n\t{}".format(
                        self.__class__.__name__, "\n\t".join(error_msgs)
                    )
                )

        return missing_keys, unexpected_keys

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, map_location=None, **kwargs):
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        print("Checkpoint loaded successfully.")

        hparams = checkpoint["hyper_parameters"]
        hparams["x0_model_class"] = FAESM_Base

        print("Instantiating model ...")
        model = cls(**hparams)
        print("Loading state dict ...")
        model.load_state_dict(checkpoint["state_dict"])

        print("Model loaded and ready.")
        return model

    def training_step(self, batch, batch_idx):
        if batch[0].size(0) == 0:
            # Create a dummy loss that still requires grad
            dummy_param = next(self.parameters())
            loss = dummy_param.sum() * 0.0  # requires grad, produces 0.0
            info = {
                "vb_loss": loss.detach().item(),
                "t": torch.tensor(0.0, device=self.device),
                "x_t_length": torch.tensor(0.0, device=self.device),
            }
        else:
            if len(batch) == 2:
                x, attn_mask = batch
                loss, info = self.forward(x.long(), attn_mask)
            elif len(batch) == 5:
                x, t, S, x_t, log_alignments = batch
                loss, info = self.forward_preprocessed(
                    x.long(), t.float(), S, x_t.int(), log_alignments.float()
                )
                attn_mask = None
            if self.sample_x is None:
                self.sample_x = x[:1]
                self.sample_a = None if attn_mask is None else attn_mask[:1]

            if torch.isnan(loss):
                print("Loss is NaN! Exiting!")
                exit()

        self.log("train_loss", info["vb_loss"], sync_dist=True)
        # self.log('train_ce_loss', info['ce_loss'], sync_dist=True)
        if "t" in info:
            self.log("batch_t", info["t"], sync_dist=True)
        if "x_t_length" in info:
            self.log("x_t_length", info["x_t_length"], sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if batch[0].size(0) == 0:
            # Don't return yet because we need to log for sync_dist = True
            info = {
                "vb_loss": torch.tensor(0.0, device=self.device),
                "x_0_length": torch.tensor(0.0, device=self.device),
            }
            kl_1 = 0.0
        elif len(batch) == 2:
            x, attn_mask = batch
            loss, info = self.forward(x.long(), attn_mask)
            kl_1 = self.get_kl_t1(x.long()).detach().item()
        elif len(batch) == 5:
            x, t, S, x_t, log_alignments = batch
            loss, info = self.forward_preprocessed(
                x.long(), t.float(), S, x_t.int(), log_alignments.float()
            )
            kl_1 = self.get_kl_t1(x.long()).detach().item()

        self.log(
            "val_l01", info["vb_loss"], on_step=True, on_epoch=True, sync_dist=True
        )
        self.log("val_l1", kl_1, on_step=True, on_epoch=True, sync_dist=True)
        self.log(
            "val_len_x", info["x_0_length"], on_step=True, on_epoch=True, sync_dist=True
        )
        # self.log('val_ce_loss', info['ce_loss'], on_step=False, on_epoch=True, sync_dist=True)
        loss_dict = {
            # "val_ce_loss": info['ce_loss'],
            "val_l01": info["vb_loss"],
            "val_l1": kl_1,
        }
        return loss_dict

    @rank_zero_only
    def on_validation_epoch_end(
        self,
    ):
        # generate image
        if self.sample_x is not None:
            with torch.no_grad():
                if self.tokenizer is None:
                    gif_fname, img_fname = get_gif(
                        self.sample_x,
                        self.sample_a,
                        self,
                        self.gen_trans_step,
                        self.n_gen_images,
                    )
                    if gif_fname is not None:
                        if isinstance(self.logger, pl.loggers.WandbLogger):
                            wandb.log({"sample_gif": wandb.Image(gif_fname)})
                            wandb.log({"sample_gif_last": wandb.Image(img_fname)})
                else:
                    last_text, gen_text = get_text(
                        self.sample_x,
                        self.sample_a,
                        self,
                        self.gen_trans_step,
                        self.n_gen_images,
                        self.tokenizer,
                    )
                    if last_text is not None:
                        if isinstance(self.logger, pl.loggers.WandbLogger):
                            joined_text = "\n".join(last_text)
                            wandb.log(
                                {
                                    f"sample_text_{self.current_epoch}": wandb.Table(
                                        columns=["text"], data=[[joined_text]]
                                    )
                                }
                            )
                            joined_text_gen = ["\n".join(t) for t in gen_text]
                            wandb.log(
                                {
                                    f"sample_text_process_{self.current_epoch}": wandb.Table(
                                        columns=["text"],
                                        data=[[jt] for jt in joined_text_gen],
                                    )
                                }
                            )
        torch.cuda.empty_cache()

    def on_before_optimizer_step(self, optimizer):
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=self.grad_clip_val)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
                return float(current_step) / float(max(1, self.warmup_steps))
            return 1.0  # Keep LR constant after warmup

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        return {
            "optimizer": optimizer,
            "gradient_clip_val": self.grad_clip_val,
            "weight_decay": self.weight_decay,
            "gradient_clip_algorithm": "norm",
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",  # important: update every step
                "frequency": 1,
            },
        }
        
    def tokenize_batch(self, batch):
        tokenized_seqs = self.tokenizer([s[: self.max_len] for s in batch[0]]).input_ids
        x = pad_sequence(
            [torch.tensor(s) for s in tokenized_seqs],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        return x

    def process(self, batch, subbatch_size=64):
        x = self.tokenize_batch(batch).to(self.device)
        t, S, x_t = self.sample_point(x)

        lengths = (x_t != self.pad_token_id).sum(dim=1)
        _, sorted_indices = torch.sort(lengths, descending=True)
        x = x[sorted_indices]
        t = t[sorted_indices]
        S = S[sorted_indices]
        x_t = x_t[sorted_indices]

        log_alignments = torch.full(x_t.shape, float("-inf"), device=self.device)

        for i in range(0, x.shape[0], subbatch_size):
            x_full_dims = (x[i : i + subbatch_size] != self.pad_token_id).any(dim=0)
            x_t_full_dims = x_t[i] != self.pad_token_id

            subbatch_log_aligments = get_deletion_log_alignments(
                x[i : i + subbatch_size, x_full_dims],
                x_t[i : i + subbatch_size, x_t_full_dims],
                pad_id=self.pad_token_id,
            )[0]

            log_alignments[i : i + subbatch_size, x_t_full_dims] = (
                subbatch_log_aligments
            )

        return (
            x.to(torch.int8),
            t.to(torch.float16),
            S.to(torch.int16),
            x_t.to(torch.int8),
            log_alignments.to(torch.float16),
        )