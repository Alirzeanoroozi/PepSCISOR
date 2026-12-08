from torch import nn

from .esm import FAEsmForMaskedLM

class FAESM_Base(nn.Module):
    def __init__(self, hf_model_name="esm2_t6_8M_UR50D", **kwargs):
        super().__init__()
        print(f"Using FAESM model {hf_model_name}")
        conditioning_dim = kwargs.get("d_embedding", 128)
        pretrained = kwargs.get("pretrained", True)
        target_conditioning = kwargs.get("target_conditioning", True)
        target_conditioning_dim = kwargs.get("target_conditioning_dim", 128)
        
        self.faesm = FAEsmForMaskedLM.from_pretrained(
            pretrained_model_name_or_path=f"facebook/{hf_model_name}",
            use_fa=True,
            conditioning_dim=conditioning_dim,
            load_pretrained_weights=pretrained,
            target_conditioning=target_conditioning,
            target_conditioning_dim=target_conditioning_dim,
        )
        self.embed_dim = (
            self.faesm.esm.embeddings.word_embeddings.embedding_dim
        )  # 320 for smallest ESM, 480 for 35M
        self.proj = nn.Linear(self.embed_dim, 1)

    def forward(self, x, t, input_mask=None, S=None, target_conditioning=None):
        cond = t if S is None else S
        embeddings = self.faesm(input_ids=x, attention_mask=input_mask, conditioning=cond, target_conditioning=target_conditioning)["last_hidden_state"]
        preds = self.proj(embeddings).squeeze()
        return preds
