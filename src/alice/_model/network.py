"""ALICE architecture with the paper checkpoint parameter layout. See NOTICE."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
from .embedding.transformer import FeaturesTransformer

EMBED_DIM = 128

# FeaturesTransformer arguments of the nori-6m reference, as introspected by
# scratch_encoder._config_from on 2026-09-17, with the scratch-encoder overrides applied
# (nlayers=1, device/dtype=None). The transformer stack is stubbed out below, so nlayers only
# determines how many (unused, unregistered) layers get constructed.
NORI_ENCODER_CONFIG = dict(
    preprocess_config_x={"num_features": 2, "nan_handling_enabled": True,
                         "normalize_on_train_only": True, "normalize_x": True,
                         "remove_outliers": False, "normalize_by_used_features": True},
    encoder_config_x={"num_features": 2, "embedding_size": 128, "mask_embedding_size": 128,
                      "encoder_use_bias": True, "numeric_embed_type": "RBF",
                      "RBF_config": {"token_embed_dim": 16, "n_kernels": 64, "sigma": 0.5,
                                     "use_learn_sigma": False, "use_learn_embeddings": False,
                                     "use_random_kernels": False,
                                     "use_original_features": False}},
    encoder_config_y={"num_inputs": 1, "embedding_size": 128, "nan_handling_y_encoder": True,
                      "max_num_classes": 10},
    decoder_config={"num_classes": 10, "num_reg_quantiles": 999},
    nlayers=1, nhead=2, embed_dim=EMBED_DIM, hid_dim=384,
    feature_positional_embedding_type="none", feature_positional_embedding_num_slots=1000,
    mask_prediction=False, features_per_group=2, dropout=0, pre_norm=True,
    activation="swiglu", layer_norm_eps=1e-05, device=None, dtype=None,
    recompute_attn=False, mlp_use_residual=False, layer_arch="smf", norm_type="rmsnorm",
    deepnorm_alpha=0.25, use_target_aware_embedding=True, use_column_specific_y_aware=True,
    use_logn_attention=False, use_learnable_attn_temperature=False, attn_n_ref=1024.0,
)


# ============================================================================== encoder
class _PassthroughEncoder(nn.Module):
    """Stands in for FeaturesTransformer.transformer_encoder: captures its input, returns it.
    The forward there does `self.transformer_encoder(...)[0]`, so return an indexable tuple."""
    def __init__(self):
        super().__init__()
        self.captured = None

    def forward(self, x, *args, **kwargs):
        self.captured = x
        return (x, None, None)


class ScratchEncoder(nn.Module):
    """Random-init Nori input pipeline -> (N, C+1, E) column tokens, trainable end to end.

    Uses Nori's FeaturesTransformer for its column/target embedding front end (RBF numeric
    embedding, y encoder, target-aware embedding) with the 16-block transformer replaced by a
    passthrough, so no attention block ever runs here. Nothing is loaded from a checkpoint.

    symmetric=True treats y as an ordinary column: all C+1 columns go through encoder_x and the
    target-aware bias is off. Not used by the 2M/5M runs (they are target-aware)."""
    def __init__(self, embed_dim=EMBED_DIM, device="cpu", symmetric=False):
        super().__init__()
        cfg = dict(NORI_ENCODER_CONFIG)
        cfg["embed_dim"] = embed_dim
        self.features_per_group = int(cfg["features_per_group"])
        self.symmetric = symmetric
        if symmetric:
            cfg["use_target_aware_embedding"] = False
        self.backbone = FeaturesTransformer(**cfg)          # RANDOM init
        self.stub = _PassthroughEncoder()
        self.backbone.transformer_encoder = self.stub
        self.embed_dim = embed_dim
        self.to(device)

    def forward(self, X, y):
        """X (N, C), y (N,) -> (N, C+1, E). Each column is repeated features_per_group times
        so one token corresponds to exactly one column, index-aligned with the adjacency."""
        assert X.dim() == 2 and y.dim() == 1 and len(X) == len(y)
        n, c = X.shape
        g = self.features_per_group
        if self.symmetric:
            X = torch.cat([X, y[:, None]], dim=1)
            y = torch.zeros_like(y)
            c = c + 1
        Xg = torch.cat([X, X[:1]], 0).repeat_interleave(g, dim=1)[None]   # (1, N+1, C*g)
        yb = torch.cat([y, torch.zeros(1, dtype=y.dtype, device=y.device)])[None]
        self.stub.captured = None
        self.backbone(x=Xg, y=yb, eval_pos=n, task_type="reg")
        z = self.stub.captured
        assert z is not None, "passthrough stub never fired -- FeaturesTransformer changed?"
        assert z.dim() == 4, f"expected [B, S, T+1, E], got {tuple(z.shape)}"
        z = z[0, :n]                                        # drop the dummy query row
        assert z.shape[1] == c + 1, f"{z.shape[1]} tokens for {c} columns + target"
        assert z.shape[2] == self.embed_dim
        if self.symmetric:
            z = z[:, :c]                                    # y already IS token c-1
        return z


# ========================================================================= graph encoder
class _Attn(nn.Module):
    """Pre-norm self-attention + FFN over whatever axis the caller folds into dim 1."""
    def __init__(self, d, nhead, ff_mult=2, dropout=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Linear(ff_mult * d, d))

    def forward(self, z):                                   # (B, L, d)
        h = self.n1(z)
        a, _ = self.attn(h, h, h, need_weights=False)
        z = z + a
        return z + self.ff(self.n2(z))


class STBlock(nn.Module):
    """Attention ACROSS ROWS, then MLP, then attention ACROSS COLUMNS (Nori's 'smf' order)."""
    def __init__(self, d, nhead):
        super().__init__()
        self.row = _Attn(d, nhead)
        self.feat = _Attn(d, nhead)
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, z):                                   # (N, T, d)
        z = self.row(z.transpose(0, 1)).transpose(0, 1)     # tokens as batch -> rows attend
        z = z + self.mlp(self.norm(z))
        return self.feat(z)                                 # rows as batch -> columns attend


class FeatureAttnBlock(nn.Module):
    """Self-attention across the T node tokens (applied to the pooled (1, T, d) states)."""
    def __init__(self, d, nhead=4, ff_mult=2, dropout=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff_mult * d), nn.GELU(), nn.Linear(ff_mult * d, d))

    def forward(self, z):                                   # (B, T, d)
        a, _ = self.attn(self.n1(z), self.n1(z), self.n1(z), need_weights=False)
        z = z + a
        return z + self.ff(self.n2(z))


class RowPool(nn.Module):
    """Collapse the row axis permutation-invariantly: mean+std per node token, projected."""
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(2 * d, d)

    def forward(self, z):                                   # (N, T, d) -> (T, d)
        return self.proj(torch.cat([z.mean(0), z.std(0, unbiased=False)], dim=-1))


class GraphEncoder(nn.Module):
    """(N, T, E) column tokens -> (T, d) node states. Formerly HyperNet3.encode.

    n_blocks STBlocks let rows and columns attend; RowPool removes the row axis; n_pooled_blocks
    FeatureAttnBlocks let the node states attend to each other. Row order carries no
    information anywhere in this stack (pooling is mean+std), and rows above max_rows are
    linspace-subsampled."""
    def __init__(self, embed_dim=EMBED_DIM, d=128, nhead=4, n_blocks=3, n_pooled_blocks=2,
                 max_rows=256):
        super().__init__()
        self.max_rows = max_rows
        self.inp = nn.Linear(embed_dim, d)
        self.blocks = nn.ModuleList([STBlock(d, nhead) for _ in range(n_blocks)])
        self.pool = RowPool(d)
        self.pooled_blocks = nn.ModuleList([FeatureAttnBlock(d, nhead) for _ in range(n_pooled_blocks)])
        self.out_norm = nn.LayerNorm(d)
        # Unused by the DAG head. Kept ONLY because they exist in every trained checkpoint
        # (HyperNet3 with student="linear"); dropping them would break strict loading.
        self.feat_head = nn.Linear(d, 1)
        self.bias_head = nn.Linear(d, 1)
        for head in (self.feat_head, self.bias_head):
            nn.init.zeros_(head.bias)
            nn.init.normal_(head.weight, std=0.02)

    def encode(self, Z):
        assert Z.dim() == 3, f"expected (N, T, E), got {tuple(Z.shape)}"
        N = Z.shape[0]
        if N > self.max_rows:
            Z = Z[torch.linspace(0, N - 1, self.max_rows, device=Z.device).long()]
        z = self.inp(Z)
        for blk in self.blocks:
            z = blk(z)                                      # (N, T, d)
        S = self.pool(z)[None]                              # (1, T, d)
        for blk in self.pooled_blocks:
            S = blk(S)
        return self.out_norm(S)[0]                          # (T, d)

    forward = encode


# ================================================================================ head
class DAGHead(nn.Module):
    """(T, d) node states -> (T, T) edge logits, row = parent, column = child.

    logits = A(S) B(S)^T / sqrt(r) + src(S) + dst(S)^T. The bilinear term scores each ordered
    pair; src/dst are per-node biases (tendency to cause anything / to be caused by anything)
    that add a rank-2 row+column offset. Raw logits including the diagonal are returned;
    callers mask the diagonal. Nothing writes -inf, so no NaN can leak into backward."""
    def __init__(self, d=128, r=64):
        super().__init__()
        self.r = r
        self.A = nn.Linear(d, r, bias=False)                # node i as a CAUSE
        self.B = nn.Linear(d, r, bias=False)                # node j as an EFFECT
        self.src = nn.Linear(d, 1)
        self.dst = nn.Linear(d, 1)
        for m in (self.A, self.B, self.src, self.dst):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, S):
        assert S.dim() == 2, f"expected (T, d), got {tuple(S.shape)}"
        a, b = self.A(S), self.B(S)
        return (a @ b.t()) / math.sqrt(self.r) + self.src(S) + self.dst(S).t()


# =========================================================================== estimator
LEGACY_TAG_KEYS = ("lag_emb.weight", "group_gain", "scale_proj.weight", "scale_proj.bias", "scale_gain")


class DAGEstimator(nn.Module):
    """The full model: ScratchEncoder -> GraphEncoder -> DAGHead.

    forward(X, y, null_target=False) -> (C+1, C+1) logits over the column tokens (features
    then the target slot). The model has NO notion of where a table came from: a time series
    reaches it as a table of lag columns (see table.py) and is scored like any other table.

      null_target=True      replace the target token with the learned `null_token` -> symmetric
                            full-matrix mode with no privileged column; y is then only a
                            valid-variance placeholder.

    The magnitude tag (`scale_proj`/`scale_gain`) and the lag/station tags (`lag_emb`,
    `group_gain`) of earlier checkpoints are gone: the first made time series a privileged
    input, the second never received a gradient. The public loader requires this checkpoint format."""
    def __init__(self, embed_dim=EMBED_DIM, d=128, r=64, nhead=4, n_blocks=3, n_pooled_blocks=2,
                 max_rows=256, symmetric=False, device="cpu"):
        super().__init__()
        self.enc = ScratchEncoder(embed_dim=embed_dim, device=device, symmetric=symmetric)
        self.hyp = GraphEncoder(embed_dim=embed_dim, d=d, nhead=nhead, n_blocks=n_blocks,
                                n_pooled_blocks=n_pooled_blocks, max_rows=max_rows)
        self.head = DAGHead(d, r)
        self.max_rows = max_rows
        self.nhead = nhead
        E = self.enc.embed_dim
        self.null_token = nn.Parameter(torch.zeros(E))    # null-target token (symmetric mode)
        nn.init.normal_(self.null_token, std=0.02)
        self.row_pool = "meanstd"
        self.to(device)

    def encode_nodes(self, X, y, null_target=False):
        """(X, y) -> (T, d) node states. Shared by forward and graph_repr."""
        if len(X) > self.max_rows:
            idx = torch.linspace(0, len(X) - 1, self.max_rows, device=X.device).long()
            X, y = X[idx], y[idx]
        z = self.enc(X, y)                                  # (N, T, E)
        if null_target:
            z = z.clone()
            z[:, -1, :] = self.null_token
        return self.hyp.encode(z)

    def forward(self, X, y, null_target=False):
        return self.head(self.encode_nodes(X, y, null_target))

    def graph_repr(self, X, y, null_target=False):
        """Permutation-invariant episode embedding (mean over node states)."""
        return self.encode_nodes(X, y, null_target).mean(0)

    # -- checkpoints ------------------------------------------------------------------
    def arch_meta(self):
        """The fields a checkpoint needs to rebuild this model."""
        return {"d": self.head.A.in_features, "r": self.head.r, "n_blocks": len(self.hyp.blocks),
                "n_pooled_blocks": len(self.hyp.pooled_blocks), "nhead": self.nhead,
                "max_rows": self.max_rows, "row_pool": self.row_pool,
                "encoder": "scratch_sym" if self.enc.symmetric else "scratch", "alice_table_version": 2}
