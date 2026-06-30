"""FlexAttention graph transformer, single-pass variant.

V-augmented single-pass flex_attention. The edge update follows the
attention-map family — ~32× smaller edge activation than the dense bilinear
``Q⊙K`` path in ``transformer_model.py`` — and folds the two ``flex_attention``
calls (one for ``weighted_V``, one for the ``attn_map`` via ``V=identity``)
into a single call by V-augmentation: ``V_aug = concat(V, id_mat)``. The
output's first ``df`` columns are exactly ``weighted_V``; the trailing ``n``
columns are exactly the ``(bs, n_head, n, n)`` attention map. Math is
identical to the two-pass variant (same Q, K, scores, softmax) — only
kernel scheduling changes.

Caveat: the flex-attn kernel allocates its per-query output accumulator in
SRAM/registers with width equal to V's feature dim. With ``D_v = df + n``,
this grows linearly in n; for ``n ≲ 128`` it's a clear win (single launch +
no Q@K recompute), for ``n ≳ 256`` it can regress because ``BLOCK_M`` has to
shrink. Benchmark before adopting on large graphs.
"""

import math

import torch
import torch.nn as nn
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.normalization import LayerNorm
from torch.nn import functional as F
from torch import Tensor
from torch.nn.attention.flex_attention import flex_attention, BlockMask, create_block_mask

from src import utils
from flow_matching import flow_matching_utils
from models.layers import Xtoy, Etoy, masked_softmax

BLOCK_SIZE = 32

_compiled_flex_attention = None


def _get_flex_attn(use_compile: bool):
    if not use_compile:
        return flex_attention
    global _compiled_flex_attention
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention, dynamic=True)
    return _compiled_flex_attention


def _cfg_get(cfg, key, default):
    if cfg is None:
        return default
    return cfg.get(key, default)


def _softsign(x):
    return x / (1.0 + x.abs())


class XEyTransformerLayer(nn.Module):
    """Single-pass flex_attention transformer layer."""

    def __init__(
        self,
        dx: int,
        de: int,
        dy: int,
        n_head: int,
        dim_ffX: int = 2048,
        dim_ffE: int = 128,
        dim_ffy: int = 2048,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        device=None,
        dtype=None,
        use_compile: bool = True,
        flex_block_size: int = None,
    ) -> None:
        kw = {"device": device, "dtype": dtype}
        super().__init__()

        self.self_attn = NodeEdgeBlockFlexAtt(dx, de, dy, n_head,
            use_compile=use_compile, flex_block_size=flex_block_size, **kw)

        self.linX1 = Linear(dx, dim_ffX, **kw)
        self.linX2 = Linear(dim_ffX, dx, **kw)
        self.normX1 = LayerNorm(dx, eps=layer_norm_eps, **kw)
        self.normX2 = LayerNorm(dx, eps=layer_norm_eps, **kw)
        self.dropoutX1 = Dropout(dropout)
        self.dropoutX2 = Dropout(dropout)
        self.dropoutX3 = Dropout(dropout)

        self.linE1 = Linear(de, dim_ffE, **kw)
        self.linE2 = Linear(dim_ffE, de, **kw)
        self.normE1 = LayerNorm(de, eps=layer_norm_eps, **kw)
        self.normE2 = LayerNorm(de, eps=layer_norm_eps, **kw)
        self.dropoutE1 = Dropout(dropout)
        self.dropoutE2 = Dropout(dropout)
        self.dropoutE3 = Dropout(dropout)

        self.lin_y1 = Linear(dy, dim_ffy, **kw)
        self.lin_y2 = Linear(dim_ffy, dy, **kw)
        self.norm_y1 = LayerNorm(dy, eps=layer_norm_eps, **kw)
        self.norm_y2 = LayerNorm(dy, eps=layer_norm_eps, **kw)
        self.dropout_y1 = Dropout(dropout)
        self.dropout_y2 = Dropout(dropout)
        self.dropout_y3 = Dropout(dropout)

        self.activation = F.relu

    def forward(self, X: Tensor, E: Tensor, y, node_mask: Tensor, block_mask=None):
        newX, newE, new_y = self.self_attn(X, E, y, node_mask=node_mask, block_mask=block_mask)

        newX_d = self.dropoutX1(newX)
        X = self.normX1(X + newX_d)

        newE_d = self.dropoutE1(newE)
        E = self.normE1(E + newE_d)

        new_y_d = self.dropout_y1(new_y)
        y = self.norm_y1(y + new_y_d)

        ff_outputX = self.linX2(self.dropoutX2(self.activation(self.linX1(X))))
        ff_outputX = self.dropoutX3(ff_outputX)
        X = self.normX2(X + ff_outputX)

        ff_outputE = self.linE2(self.dropoutE2(self.activation(self.linE1(E))))
        ff_outputE = self.dropoutE3(ff_outputE)
        E = self.normE2(E + ff_outputE)

        ff_output_y = self.lin_y2(self.dropout_y2(self.activation(self.lin_y1(y))))
        ff_output_y = self.dropout_y3(ff_output_y)
        y = self.norm_y2(y + ff_output_y)

        return X, E, y


class NodeEdgeBlockFlexAtt(nn.Module):
    """V-augmented single-pass flex_attention for both X & attn_map."""

    def __init__(self, dx, de, dy, n_head, use_compile=True, flex_block_size=None, **kwargs):
        super().__init__()
        assert dx % n_head == 0, f"dx: {dx} -- nhead: {n_head}"
        self.dx = dx
        self.de = de
        self.dy = dy
        self.df = int(dx / n_head)
        self.n_head = n_head
        # Allow overriding the V-aug block size (default: 32 fp32, 64 bf16)
        # For large graphs (n > 256), smaller blocks may be needed to avoid Triton OOM
        self._flex_block_size = flex_block_size

        self.use_attn_map_edge_update = True
        self.use_fused_attn_map_edge_output = True
        self.use_attn_map_edge_refresh_bottleneck = False
        self.use_single_pass_step5_dense = False
        self.use_v_augmented_attn = True  # single-pass variant: fused V-augmented flex_attention

        self.flex_attn = _get_flex_attn(use_compile)

        self.q = Linear(dx, dx)
        self.k = Linear(dx, dx)
        self.v = Linear(dx, dx)

        self.e_mul_attn = Linear(de, n_head)
        self.y_mul_attn = Linear(dy, n_head, bias=False)
        self.e_bias_attn = Linear(de, n_head)
        self.y_bias_attn = Linear(dy, n_head, bias=False)

        self.y_y = Linear(dy, dy)
        self.x_y = Xtoy(dx, dy)
        self.e_y = Etoy(de, dy)

        self.x_out = Linear(dx, dx)
        self.y_out = nn.Sequential(nn.Linear(dy, dy), nn.ReLU(), nn.Linear(dy, dy))

        self.head_to_edge_hidden = Linear(n_head, dx, bias=False)
        self.y_e_mul = Linear(dy, dx)
        self.y_e_add = Linear(dy, dx)
        self.e_out = Linear(dx, de)

    def forward(self, X, E, y, node_mask, block_mask=None):
        bs, n, _ = X.shape
        x_mask = node_mask.unsqueeze(-1) * 1
        e_mask1 = x_mask.unsqueeze(2)
        e_mask2 = x_mask.unsqueeze(1)
        edge_mask = e_mask1 * e_mask2
        edge_mask_sq = edge_mask.squeeze(-1)

        Q = self.q(X) * x_mask
        K = self.k(X) * x_mask
        V = self.v(X) * x_mask
        flow_matching_utils.assert_correctly_masked(Q, x_mask)

        Q = Q.reshape((bs, n, self.n_head, self.df))
        K = K.reshape((bs, n, self.n_head, self.df))
        V = V.reshape((bs, n, self.n_head, self.df))

        e_mul = self.e_mul_attn(E)
        y_mul = self.y_mul_attn(y).view(bs, 1, 1, self.n_head)
        edge_feature_mul = (e_mul + y_mul - 1) * edge_mask + 1
        edge_feature_mul = _softsign(edge_feature_mul.permute(0, 3, 1, 2))

        e_bias = self.e_bias_attn(E)
        y_bias = self.y_bias_attn(y).view(bs, 1, 1, self.n_head)
        edge_features_bias = _softsign(e_bias + y_bias) * edge_mask
        edge_features_bias = edge_features_bias - 1e9 * (
            1 - node_mask.unsqueeze(-1).unsqueeze(-1) * 1
        )
        edge_features_bias = edge_features_bias.permute(0, 3, 1, 2)

        def score_fn_edgefeatures(score, b, h, q_idx, k_idx):
            return (
                score * (edge_feature_mul[b, h, q_idx, k_idx] + 1)
                + edge_features_bias[b, h, q_idx, k_idx]
            )

        Q = Q.permute(0, 2, 1, 3)
        K = K.permute(0, 2, 1, 3)
        V = V.permute(0, 2, 1, 3)

        # ---- V-augmented single-pass: V_aug = [V | id_mat] along value-feature axis ----
        id_mat = torch.eye(n, device=Q.device, dtype=Q.dtype)
        id_mat = id_mat.unsqueeze(0).unsqueeze(0).expand(bs, self.n_head, -1, -1)
        row_mask = node_mask.unsqueeze(1).unsqueeze(-1)
        col_mask = node_mask.unsqueeze(1).unsqueeze(1)
        id_mat = id_mat * row_mask * col_mask * edge_mask_sq.unsqueeze(1)

        V_aug = torch.cat([V, id_mat], dim=-1)  # (bs, n_head, n, df + n)

        # V-aug inflates per-query accumulator from BLOCK_M*df to BLOCK_M*(df+n).
        # SRAM budget on H100 is ~167KB for raw flex, ~227KB total per SM.
        # Empirical limits for V-aug with torch.compile:
        #   fp32 + BLOCK_M=BLOCK_N=32 + n≈500 -> ~288KB (OOM)
        #   fp32 + BLOCK_M=BLOCK_N=16 + n≈500 -> ~160KB (should fit)
        #   bf16 + BLOCK_M=BLOCK_N=64 + n≈500 -> ~170KB (OK per earlier tests)
        #   bf16 + BLOCK_M=BLOCK_N=32 + n≈500 -> ~120KB (safe)
        # Pick tile size by dtype; allow override via flex_block_size for large graphs.
        if self._flex_block_size is not None:
            v_aug_block = self._flex_block_size
        elif Q.dtype == torch.bfloat16:
            v_aug_block = 64
        else:
            v_aug_block = 16 if n > 256 else 32  # smaller blocks for large graphs
        out = self.flex_attn(
            Q, K, V_aug,
            block_mask=block_mask,
            score_mod=score_fn_edgefeatures,
            kernel_options={
                "BLOCK_M": v_aug_block, "BLOCK_N": v_aug_block,
                "BLOCK_M1": v_aug_block, "BLOCK_N1": v_aug_block,
                "BLOCK_M2": v_aug_block, "BLOCK_N2": v_aug_block,
                "FORCE_USE_FLEX_ATTENTION": True,
            },
        )
        assert out.shape == (bs, self.n_head, n, self.df + n)

        weighted_V = out[..., : self.df]
        attn_map = out[..., self.df :] * edge_mask_sq.unsqueeze(1)

        newX = weighted_V.permute(0, 2, 1, 3).reshape(bs, n, self.n_head * self.df)

        # ---- E path: fused (n_head -> dx -> de) projection of the attn map ----
        attn_features = attn_map.permute(0, 2, 3, 1)            # (bs, n, n, n_head)

        proj_w = self.head_to_edge_hidden.weight                # (dx, n_head)
        hidden_scale = self.y_e_mul(y) + 1                      # (bs, dx)
        hidden_add = self.y_e_add(y)                            # (bs, dx)

        scaled_w = hidden_scale.unsqueeze(-1) * proj_w.unsqueeze(0)        # (bs, dx, n_head)
        eff_w = torch.einsum("od,bdh->boh", self.e_out.weight, scaled_w)   # (bs, de, n_head)
        eff_b = F.linear(hidden_add, self.e_out.weight, self.e_out.bias)   # (bs, de)

        newE = torch.einsum("bijh,bdh->bijd", attn_features, eff_w)
        newE = newE + eff_b.unsqueeze(1).unsqueeze(1)
        newE = newE * edge_mask
        flow_matching_utils.assert_correctly_masked(newE, edge_mask)

        newX = self.x_out(newX) * x_mask
        flow_matching_utils.assert_correctly_masked(newX, x_mask)

        new_y = self.y_y(y) + self.x_y(X) + self.e_y(E)
        new_y = self.y_out(new_y)
        return newX, newE, new_y


class GraphTransformerFlexAttSinglePass(nn.Module):
    """FlexAttention graph transformer, single-pass (V-augmented) variant."""

    _REQUIRED_CFG = {
        "use_attn_map_edge_update": True,
        "use_fused_attn_map_edge_output": True,
        "use_attn_map_edge_refresh_bottleneck": False,
        "use_single_pass_step5_dense": False,
    }

    def __init__(
        self,
        n_layers: int,
        input_dims: dict,
        hidden_mlp_dims: dict,
        hidden_dims: dict,
        output_dims: dict,
        act_fn_in: nn.ReLU(),
        act_fn_out: nn.ReLU(),
        rope: bool = False,
        max_n: int = 0,
        edge_update_type: str = "original",
        flex_cfg=None,
    ):
        if edge_update_type != "original":
            raise ValueError("singlepass only supports edge_update_type='original'")
        if rope:
            raise ValueError("singlepass does not support rope=True")
        for k, v in self._REQUIRED_CFG.items():
            if _cfg_get(flex_cfg, k, v) != v:
                raise ValueError(f"singlepass requires flex.{k}={v}")

        super().__init__()
        self.n_layers = n_layers
        self.n_heads = hidden_dims["n_head"]
        self.out_dim_X = output_dims["X"]
        self.out_dim_E = output_dims["E"]
        self.out_dim_y = output_dims["y"]

        use_compile = bool(_cfg_get(flex_cfg, "use_compile", True))
        v_aug_block_size = _cfg_get(flex_cfg, "v_aug_block_size", None)
        self.block_mask_mode = "and" if _cfg_get(flex_cfg, "use_block_mask_and", False) else "or"

        req_bs = max(1, int(_cfg_get(flex_cfg, "block_size", BLOCK_SIZE)))
        if use_compile and req_bs % 32 != 0:
            req_bs = max(32, ((req_bs + 31) // 32) * 32)
        self.block_size = req_bs

        self.mlp_in_X = nn.Sequential(
            nn.Linear(input_dims["X"], hidden_mlp_dims["X"]), act_fn_in,
            nn.Linear(hidden_mlp_dims["X"], hidden_dims["dx"]), act_fn_in,
        )
        self.mlp_in_E = nn.Sequential(
            nn.Linear(input_dims["E"], hidden_mlp_dims["E"]), act_fn_in,
            nn.Linear(hidden_mlp_dims["E"], hidden_dims["de"]), act_fn_in,
        )
        self.mlp_in_y = nn.Sequential(
            nn.Linear(input_dims["y"] + 64, hidden_mlp_dims["y"]), act_fn_in,
            nn.Linear(hidden_mlp_dims["y"], hidden_dims["dy"]), act_fn_in,
        )

        self.tf_layers = nn.ModuleList(
            [
                XEyTransformerLayer(
                    dx=hidden_dims["dx"],
                    de=hidden_dims["de"],
                    dy=hidden_dims["dy"],
                    n_head=hidden_dims["n_head"],
                    dim_ffX=hidden_dims["dim_ffX"],
                    dim_ffE=hidden_dims["dim_ffE"],
                    use_compile=use_compile,
                    flex_block_size=v_aug_block_size,
                )
                for _ in range(n_layers)
            ]
        )

        self.mlp_out_X = nn.Sequential(
            nn.Linear(hidden_dims["dx"], hidden_mlp_dims["X"]), act_fn_out,
            nn.Linear(hidden_mlp_dims["X"], output_dims["X"]),
        )
        self.mlp_out_E = nn.Sequential(
            nn.Linear(hidden_dims["de"], hidden_mlp_dims["E"]), act_fn_out,
            nn.Linear(hidden_mlp_dims["E"], output_dims["E"]),
        )
        self.mlp_out_y = nn.Sequential(
            nn.Linear(hidden_dims["dy"], hidden_mlp_dims["y"]), act_fn_out,
            nn.Linear(hidden_mlp_dims["y"], output_dims["y"]),
        )

    def forward(self, X, E, y, node_mask):
        bs, orig_n, dx = X.shape
        block_size = self.block_size
        pad_len = (block_size - orig_n % block_size) % block_size
        node_mask_original = node_mask

        if pad_len:
            X = F.pad(X, (0, 0, 0, pad_len))
            E = F.pad(E, (0, 0, 0, pad_len, 0, pad_len))
            node_mask = F.pad(node_mask, (0, pad_len))

        n = orig_n + pad_len

        if self.block_mask_mode == "and":
            def block_mask_fn(b, h, q_idx, k_idx):
                return torch.logical_and(node_mask[b, q_idx], node_mask[b, k_idx])
        else:
            def block_mask_fn(b, h, q_idx, k_idx):
                return torch.logical_or(node_mask[b, q_idx], node_mask[b, k_idx])

        block_mask = create_block_mask(
            block_mask_fn, bs, None, n, n, BLOCK_SIZE=block_size, device=X.device
        )

        diag_mask = torch.eye(n, device=E.device)
        diag_mask = ~diag_mask.type_as(E).bool()
        diag_mask = diag_mask.unsqueeze(0).unsqueeze(-1).expand(bs, -1, -1, -1)

        X_to_out = X[..., : self.out_dim_X]
        E_to_out = E[..., : self.out_dim_E]
        y_to_out = y[..., : self.out_dim_y]

        new_E = self.mlp_in_E(E)
        new_E = (new_E + new_E.transpose(1, 2)) / 2

        time_emb = timestep_embedding(y[:, -1].unsqueeze(-1), 64)
        y = torch.hstack([y, time_emb])

        after_in = utils.PlaceHolder(
            X=self.mlp_in_X(X), E=new_E, y=self.mlp_in_y(y)
        ).mask(node_mask)
        X, E, y = after_in.X, after_in.E, after_in.y

        for layer in self.tf_layers:
            X, E, y = layer(X, E, y, node_mask, block_mask=block_mask)

        X = self.mlp_out_X(X)
        E = self.mlp_out_E(E)
        y = self.mlp_out_y(y)

        X = X + X_to_out
        E = (E + E_to_out) * diag_mask
        y = y + y_to_out

        E = 0.5 * (E + torch.transpose(E, 1, 2))

        X = X[:, :orig_n, :]
        E = E[:, :orig_n, :orig_n, :]

        return utils.PlaceHolder(X=X, E=E, y=y).mask(node_mask_original)


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half
    ).to(device=timesteps.device)
    args = timesteps.float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
