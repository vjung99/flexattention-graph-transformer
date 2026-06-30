# rope.py
import math
import torch
import torch.nn.functional as F


class RotaryEmbedding(torch.nn.Module):
    """
    Standard RoPE layer for a given head dimension.

    Usage
    -----
    rope = RotaryEmbedding(dim=64)       # head_dim = 64
    q_rot, k_rot = rope(q, k)            # apply before the dot-product

    Shapes
    ------
    q, k : (batch, seq_len, n_heads, head_dim)
    returns tensors of the same shape
    """

    def __init__(self, dim: int, base: float = 10_000.0, learned: bool = False):
        """
        Parameters
        ----------
        dim    : int
            Dimension of each attention head (must be even).
        base   : float, optional
            RoPE frequency base (default 10 000 as in the paper).
        learned : bool, optional
            If True, make the inverse-freq vector trainable (XPos-style).
        """
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("`dim` must be even for RoPE (got %d)" % dim)

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        if learned:
            self.inv_freq = torch.nn.Parameter(inv_freq)
        else:
            self.register_buffer("inv_freq", inv_freq, persistent=False)

    # ------------------------------------------------------------------
    def _build_sin_cos(self, seq_len: int, device=None, dtype=None):
        """Pre-compute sin & cos matrices for the current sequence length."""
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)      # (seq, dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)                # (seq, dim)
        sin, cos = emb.sin(), emb.cos()
        return sin.to(dtype), cos.to(dtype)

    # ------------------------------------------------------------------
    def forward(self, q: torch.Tensor, k: torch.Tensor, seq_len: int):
        """
        Apply rotary transformation to q and k.

        Parameters
        ----------
        q, k : tensors with shape (batch, seq_len, n_heads, head_dim)

        Returns
        -------
        (q_rot, k_rot) : tensors with the same shapes as inputs
        """
        # b, seq_len, n_heads, dim = q.shape
        sin, cos = self._build_sin_cos(seq_len, device=q.device, dtype=q.dtype)

        # reshape sin & cos for broadcasting: (seq, 1, 1, dim)
        sin = sin[:, None, None, :]
        cos = cos[:, None, None, :]

        def rotate(x):
            x1, x2 = x[..., ::2], x[..., 1::2]          # even, odd
            x_rot = torch.stack((-x2, x1), dim=-1).reshape_as(x)
            return x_rot

        q_rot = (q * cos) + (rotate(q) * sin)
        k_rot = (k * cos) + (rotate(k) * sin)
        return q_rot, k_rot


# ----------------------------------------------------------------------
# Minimal integration example
# ----------------------------------------------------------------------
if __name__ == "__main__":
    B, L, H, D = 2, 128, 8, 64          # batch, seq_len, heads, head_dim
    q = torch.randn(B, L, H, D)
    k = torch.randn(B, L, H, D)

    rope = RotaryEmbedding(dim=D)
    q_rot, k_rot = rope(q, k)

    # after this, feed q_rot & k_rot to your attention dot-product
    dots = torch.einsum("blhd,bshe->bhls", q_rot, k_rot)
    print("dots shape:", dots.shape)     # (batch, heads, seq, seq)
